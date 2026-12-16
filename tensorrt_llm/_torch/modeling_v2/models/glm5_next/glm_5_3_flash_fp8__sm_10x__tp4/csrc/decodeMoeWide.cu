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
// Decode MoE of up to 32 rows: one persistent warp-specialized kernel per call, one CTA per SM. decodeMoe.cu holds the
// kernel of at most 4 rows that this one generalizes; the shapes are the same (H = 4096, I = 512, E = 288, top-8 + the
// shared expert, w31 [E, 2I, H] e4m3 [up; gate] rows, w2 [E, H, I] e4m3, 128 x 128 block scales).
//
// Every CTA of the grid must be resident at once: CTAs wait for rows other CTAs quantize and for activations other
// CTAs' FC1 epilogues publish. decodeMoeWide() checks that the device can hold the grid.
//
// Rows and passes. Each row is quantized once, 1 x 128 to e4m3 with an FP32 scale per block (the rounding of
// fp8_quantize_1x128: amax floored at bf16(1e-10), codes x * (448 / amax), scale 1 / (448 / amax)), block q of the
// M x 32 by CTA q % G, into the caller's workspace, with a counter of quantized blocks per row. Every CTA computes the
// routing of all rows itself (sigmoid scores in the tanh form, FP32 bias, top-8 with ties to the lower expert,
// normalized weights times the routed scaling factor) and derives the same static schedule from it. The experts are
// numbered in ascending expert order after the shared expert (slot 0, every row, weight 1); an expert's rows, in
// ascending row order, form passes of up to 4 rows. A pass is a virtual slot: the shared expert's passes come first,
// then each routed expert's.
//   FC1: a tile = 4 up + 4 gate rows (all of H, 32 KB) of one virtual slot's expert, global tile order (virtual slot,
//        tile). Tiles [0, tl) go round robin over the G CTAs; the tail [tl, V x 128) goes to the G - 128 CTAs without
//        FC2 rows, about the bytes of the FC2 work they skip. A stage carries the tile's weights and its pass's rows
//        (e4m3 and scales, from the scratch, L2-resident) in one ring slot.
//   FC2: CTA c < 128 owns output rows [32 c, 32 c + 32) and walks all U experts (two per weight stage), each pass of an
//        expert adding its rows' products to per-warp FP32 accumulators in shared memory (fixed order: experts in slot
//        order, then the 8 K parts in order; deterministic, no atomics on the output).
// The producer issues the weights of the CTA's first ring of stages as soon as the schedule is known and their rows
// once every row is quantized.
// Warp roles: 8 MMA consumer warps, one producer warp (the CTA's whole stage list through a TMA bulk ring), one act
// warp (quantizes the CTA's blocks and waits for every row's, then loads FC2 activations), kNEpi FC1-epilogue warps;
// the warps but the act warp route the rows in the prologue. Before griddepcontrol.wait
// (only weights are read there) the producer issues the weights of the CTA's first stages, which are the shared
// expert's. An FC1 tile's epilogue sums the consumer warps' K slices, applies the clamped SwiGLU and the routing
// weight, publishes the pass's activation rows (e4m3 hi + lo) to the workspace and bumps the pass's counter (release);
// the act warp waits for counter == 128 (acquire) and copies the activation into the act ring. The counters are
// double-buffered by call parity (per-CTA call epochs): a call zeroes the set the next call uses.
//
// Arithmetic. FC1: e4m3 weights times e4m3 rows on the tensor cores (mma.sync m16n8k32, exact products, FP32
// accumulation), each 128-wide K block's partial times its weight scale and its row's scale in FP32. The activation
// (the FP32 clamped SwiGLU times the routing weight, at most limit^2 max(1, scaling) in magnitude, times S, the largest
// power of 2 that keeps that bound within e4m3) travels as two e4m3 parts, hi = e4m3(a) and lo = e4m3(16 (a - hi)),
// about 2^-8 relative together above e4m3's smallest normal; FC2 takes 1 / S with the weight scales. FC2: e4m3 weights
// times both parts on the tensor cores (FP32 accumulation), hi + lo / 16, each 128-wide K block's partial times its
// scale. K permutation: in a 64-wide K block, lane (g = lane / 4, t4 = lane % 4) reads bytes [16 t4, 16 t4 + 16) of its
// rows. FC1 MMA chunk ch (two per block) takes bytes 16 t4 + 8 ch + {0..3} as A / B columns 4 t4 + {0..3} and + {4..7}
// as 16 + 4 t4 + {0..3}; the B fragment (column g = row g & 3 of the pass at K half g >> 2) reads the quantized row at
// the same positions. FC2 takes the w2 rows the same way, B column g = the hi (g even) or lo (g odd) part of the
// pass's row g / 2.
#include "glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/csrc/decodeMoeWide.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace
{

constexpr int kH = kDecodeMoeHidden, kI = kDecodeMoeInter, kE = kDecodeMoeExperts, kTopK = 8;
constexpr int kMaxM = kDecodeMoeWideMaxRows;
constexpr int kPassRows = 4;                            // rows per pass (FC1 B columns per K half)
constexpr int kMaxSharedPasses = (kMaxM + kPassRows - 1) / kPassRows;
constexpr int kMaxV = kTopK * kMaxM + kMaxSharedPasses; // virtual slots: at most one per routed pick
constexpr int kMaxSlots = 1 + kTopK * kMaxM;            // the shared expert + distinct routed experts
constexpr int kTilesPerExpert = kI / 4;                 // 128 FC1 tiles of 4 up + 4 gate rows
constexpr int kKBlocks = kH / 128;                      // 32 scale blocks along H
constexpr int kCWarps = 8, kConsumers = kCWarps * 32;
constexpr int kProducerWarp = kCWarps, kActWarp = kCWarps + 1, kEpiWarp = kCWarps + 2;
constexpr int kNEpi = 6;                       // FC1 epilogue warps (round robin over tiles)
constexpr int kThreads = kConsumers + 64 + 32 * kNEpi;
constexpr int kRouteWarps = kThreads / 32 - 1; // warps that route rows in the prologue: all but the act warp
constexpr int kNS = 4;                         // ring slots
constexpr int kFc2Ctas = 128;                  // CTAs with FC2 rows (32 each)
constexpr int kMinFc1OnlyCtas = 4;             // the fewest CTAs without FC2 rows
constexpr int kMaxCtas = 160;
// SMs the grid leaves free: the NCCL kernels of the executor's CUDA object collectives (at most four CTAs on a side
// stream) can hold that many while they wait for another rank, and a CTA of this grid left waiting for an SM would
// hang the launch.
constexpr int kReservedSms = 4;
constexpr int kTailMargin = 10; // FC1 tiles kept off the FC1-only CTAs' tail
// A slot's FC1 tile: 4 up rows, then 4 gate rows kGatePad bytes further, so that an up row and a gate row at the
// same column are on different shared-memory banks (an MMA row pair reads both); or two experts' FC2 rows.
constexpr int kGatePad = 64;
constexpr int kSlotW = 8 * kH + kGatePad;
constexpr int kSlotWS = 5 * kKBlocks * 4;   // scale rows t / 32 (up) .. t / 32 + 4 (gate)
constexpr int kXRow = kH + kKBlocks * 4;    // a quantized row: e4m3 codes, then its scales
constexpr int kXPitch = kXRow + 64;         // consecutive rows on the other half of the banks
constexpr int kSlotX = kPassRows * kXPitch; // the pass's quantized rows
constexpr int kSlotXOff = kSlotW + kSlotWS;
constexpr int kSlotBytes = kSlotXOff + kSlotX;
constexpr int kNA = 4; // activation ring slots
// A pass's FC1 -> FC2 activation: per row the e4m3 hi part [I], then the lo part kActLoOff bytes further (another half
// of the banks: an MMA column pair reads both)
constexpr int kActLoOff = kI + 64;
constexpr int kActRow = kActLoOff + kI;
constexpr int kActBytes = kPassRows * kActRow;
constexpr int kFc2Pitch = 16384;                     // one expert's 32 rows x 512 in a slot
constexpr int kMaxRows2 = 32;
constexpr int kCntPad = 64;                          // counters 256 B apart
constexpr int kCntSet = kMaxV + kMaxM;               // a call's counters: passes, then rows
constexpr int kRed1Floats = kCWarps * 16 * 2;        // FC1 hand-off: [warp][g * 2 + t4 (< 2)][2]
constexpr int kAccPitch = kMaxRows2 + 1;             // FC2 accumulators: [row][32 output rows + pad]
constexpr int kSmem = kNS * kSlotBytes + kNA * kActBytes + kNEpi * kRed1Floats * 4;
constexpr float kAmaxFloor = 1.000444171950221e-10f; // bf16(1e-10), fp8_quantize_1x128's floor
static_assert(kH / kCWarps / 2 == 256, "FC1 warp split: 256-wide K slices of each K half");
static_assert(2 * kMaxM * kAccPitch * 4 <= kSlotX, "two warps' FC2 accumulators fit a slot's row part");
static_assert(kSlotW % 16 == 0 && kSlotWS % 16 == 0 && kXRow % 16 == 0 && kXPitch % 16 == 0,
    "bulk copies of 16-byte multiples to 16-byte boundaries");
static_assert(
    kXPitch % 128 == 64 && (4 * kH + kGatePad) % 128 == 64 && kActLoOff % 128 == 64, "row pairs on different banks");
static_assert(kActBytes % 16 == 0, "activations move by bulk copies");
static_assert(2 * kFc2Pitch <= kSlotW, "two experts' FC2 rows fit a slot");
static_assert(kCWarps <= 2 * kNS, "every consumer warp's FC2 accumulators have a slot");
static_assert(kMaxM <= 32, "rows are bit masks in a 32-bit word and one per lane");
static_assert(kE * (4 + 2) <= kNA * kActBytes, "the prologue's per-expert tables fit the act ring");
static_assert(kE % 32 == 0 && kE <= kThreads, "one thread per expert in the slot scan, whole warps of them");
static_assert(kFc2Ctas + kMinFc1OnlyCtas <= kMaxCtas, "the smallest grid fits under the largest");

//! The kernel's arguments: DecodeMoeArgs' operands plus the parts of the workspace.
struct MoeWideParams
{
    __nv_bfloat16 const* x; //!< [M, H]
    float const* logits;    //!< [M, E]
    float const* bias;      //!< [E]
    uint8_t const* w31;     //!< [E, 2I, H] e4m3, [up; gate]
    float const* s31;       //!< [E, 2I/128, H/128]
    uint8_t const* sw31;    //!< [2I, H] e4m3, the shared expert
    float const* ss31;      //!< [2I/128, H/128]
    uint8_t const* w2;      //!< [E, H, I] e4m3
    float const* s2;        //!< [E, H/128, I/128]
    uint8_t const* sw2;     //!< [H, I] e4m3, the shared expert
    float const* ss2;       //!< [H/128, I/128]
    uint8_t* xq;            //!< [kMaxM][kXRow] the rows' e4m3 codes, each followed by its H/128 FP32 scales
    uint8_t* act;           //!< [kMaxV][kActBytes] each pass's activation, e4m3 hi and lo per row
    //! [2][kMaxV + kMaxM] finished FC1 tiles per pass, then quantized blocks per row: set (call parity) of this call,
    //! the other is reset
    int* cnt;
    unsigned* epoch;    //!< [CTA] calls so far (every CTA runs every call: they agree on the parity)
    __nv_bfloat16* out; //!< [M, H]
    float scaling;      //!< the routed scaling factor
    float limit;        //!< the SwiGLU clamp
    float actScale;     //!< the activation's power-of-2 scale into e4m3 (448 / its bound, rounded down)
    float actScaleInv;  //!< and its inverse
    int numRows;        //!< M
};

__device__ __forceinline__ uint32_t e4m3x2ToF16x2(uint32_t v16)
{
    uint32_t r;
    uint16_t const h = static_cast<uint16_t>(v16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ void mma16816(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mmaE4m3(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t word(uint4 const& v, int j)
{
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

__device__ __forceinline__ uint32_t smemU32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbarInit(uint64_t* bar, int count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smemU32(bar)), "r"(count));
}

__device__ __forceinline__ void mbarInitFence()
{
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbarExpectTx(uint64_t* bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smemU32(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbarArrive(uint64_t* bar)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smemU32(bar)) : "memory");
}

__device__ __forceinline__ void mbarWait(uint64_t* bar, uint32_t parity)
{
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}" ::
            "r"(smemU32(bar)),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ uint64_t evictFirstPolicy()
{
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint64_t evictNormalPolicy()
{
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

// TMA bulk copy global -> shared, completing `bytes` on bar, with an L2 cache policy
__device__ __forceinline__ void bulkG2s(void* dst, void const* src, uint32_t bytes, uint64_t* bar, uint64_t pol)
{
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
            "r"(smemU32(dst)),
        "l"(src), "r"(bytes), "r"(smemU32(bar)), "l"(pol)
        : "memory");
}

__device__ __forceinline__ void bulkG2s(void* dst, void const* src, uint32_t bytes, uint64_t* bar)
{
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smemU32(dst)),
        "l"(src), "r"(bytes), "r"(smemU32(bar))
        : "memory");
}

__device__ __forceinline__ void l2Prefetch(void const* src, uint32_t bytes)
{
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(src), "r"(bytes), "l"(pol)
                 : "memory");
}

__device__ __forceinline__ int ldAcquire(int const* p)
{
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void fenceProxyAsyncGlobal()
{
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ void redReleaseAdd(int* p, int v)
{
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void consumerSync()
{
    asm volatile("bar.sync 1, %0;" ::"n"(kConsumers) : "memory");
}

// The largest key not in mask (lowest index on ties; 0 if none): a depth-4 tree.
__device__ __forceinline__ void bestOf9(
    uint32_t const (&key)[9], float const (&sc)[9], unsigned mask, uint32_t& bk, int& bi, float& bs)
{
    uint32_t v[9];
    int ix[9];
    float sv[9];
#pragma unroll
    for (int i = 0; i < 9; i++)
    {
        v[i] = ((mask >> i) & 1u) ? 0u : key[i];
        ix[i] = i;
        sv[i] = sc[i];
    }
#pragma unroll
    for (int st = 1; st < 16; st <<= 1)
    {
#pragma unroll
        for (int i = 0; i + st < 9; i += 2 * st)
        {
            bool const hi = v[i + st] > v[i]; // ties keep the lower index i
            v[i] = hi ? v[i + st] : v[i];
            ix[i] = hi ? ix[i + st] : ix[i];
            sv[i] = hi ? sv[i + st] : sv[i];
        }
    }
    bk = v[0];
    bi = ix[0];
    bs = sv[0];
}

__device__ __forceinline__ uint32_t f2ord(float f)
{
    uint32_t const b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

//! The top-8 of R rows' routing keys by the calling warp, the rows' rounds interleaved (R = 1 measured fastest): each
//! row's experts into
//! sIds[row * 8 ..] and its weights (the unbiased scores normalized, times the routed scaling factor) into sWts.
//! `bs` holds the lane's 9 correction biases (experts lane + 32 i).
template <int R>
__device__ __forceinline__ void routeRows(
    MoeWideParams const& p, int const (&row)[R], int lane, float const (&bs)[9], uint16_t* sIds, float* sWts)
{
    float sc[R][9];
    uint32_t key[R][9];
#pragma unroll
    for (int r = 0; r < R; r++)
    {
#pragma unroll
        for (int i = 0; i < 9; i++)
        {
            sc[r][i] = __ldg(p.logits + row[r] * kE + lane + 32 * i);
        }
    }
    // The score is the trtllm-gen routing kernels' sigmoid_accurate (RoutingKernel.cuh), the key its sum with the
    // bias as in their SigmoidBias preprocess, as in decodeMoe.cu.
#pragma unroll
    for (int r = 0; r < R; r++)
    {
#pragma unroll
        for (int i = 0; i < 9; i++)
        {
            sc[r][i] = 0.5f * tanhf(0.5f * sc[r][i]) + 0.5f;
            key[r][i] = f2ord(sc[r][i] + bs[i]);
        }
    }
    // top-8 of the keys (ties to the lower expert): 8 rounds of a warp max over the lanes' best keys; the winner lane
    // records its expert and score in pick k and replaces its best with the best of its keys not taken yet.
    unsigned taken[R];
    uint32_t k1[R];
    int i1[R];
    float s1[R];
#pragma unroll
    for (int r = 0; r < R; r++)
    {
        taken[r] = 0u;
        bestOf9(key[r], sc[r], 0u, k1[r], i1[r], s1[r]);
    }
#pragma unroll
    for (int k = 0; k < kTopK; k++)
    {
        uint32_t m[R];
#pragma unroll
        for (int r = 0; r < R; r++)
        {
            asm volatile("redux.sync.max.u32 %0, %2, 0xffffffff;" : "=r"(m[r]), "+r"(taken[r]) : "r"(k1[r]));
        }
#pragma unroll
        for (int r = 0; r < R; r++)
        {
            uint32_t nk;
            int ni;
            float ns;
            bestOf9(key[r], sc[r], taken[r] | (1u << i1[r]), nk, ni, ns);
            asm volatile("" : "+r"(nk), "+r"(ni), "+f"(ns));
            unsigned const tied = __ballot_sync(0xffffffffu, k1[r] == m[r]);
            bool win = k1[r] == m[r];
            if (tied & (tied - 1))
            { // several lanes hold the max: the lowest expert wins
                uint32_t const cand = win ? static_cast<uint32_t>(lane + 32 * i1[r]) : 0xffffffffu;
                win = cand == __reduce_min_sync(0xffffffffu, cand);
            }
            if (win)
            {
                sIds[row[r] * kTopK + k] = static_cast<uint16_t>(lane + 32 * i1[r]);
                sWts[row[r] * kTopK + k] = s1[r];
            }
            taken[r] = win ? taken[r] | (1u << i1[r]) : taken[r];
            k1[r] = win ? nk : k1[r];
            i1[r] = win ? ni : i1[r];
            s1[r] = win ? ns : s1[r];
        }
    }
    __syncwarp();
    // normalized weights times the routed scaling factor (lanes 0..7 = picks 0..7)
#pragma unroll
    for (int r = 0; r < R; r++)
    {
        float const w = lane < kTopK ? sWts[row[r] * kTopK + lane] : 0.f;
        float tot = w;
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        if (lane < kTopK)
        {
            sWts[row[r] * kTopK + lane] = w / tot * p.scaling;
        }
    }
}

//! The CTA's share of the rows' 128-wide blocks (blocks c, c + G, ... of the M x 32), quantized 1 x 128 to e4m3 by the
//! calling warp into the scratch; then each block's row counter in `rowCnt` (256 B apart) is bumped.
__device__ __forceinline__ void quantizeBlocks(MoeWideParams const& p, int lane, int* rowCnt)
{
    constexpr int kMaxBlocks = (kMaxM * kKBlocks + kFc2Ctas - 1) / kFc2Ctas; // per CTA, on the smallest grid
    int const c = blockIdx.x, numCtas = gridDim.x, numBlocks = p.numRows * kKBlocks;
    // lane l: elements [4 l, 4 l + 4) of each block; every load first
    uint2 raw[kMaxBlocks];
#pragma unroll
    for (int i = 0; i < kMaxBlocks; i++)
    {
        int const q = c + i * numCtas;
        raw[i] = q < numBlocks ? *reinterpret_cast<uint2 const*>(p.x + 128 * q + 4 * lane) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int i = 0; i < kMaxBlocks; i++)
    {
        int const q = c + i * numCtas;
        if (q >= numBlocks)
        {
            break;
        }
        __nv_bfloat162 const* h2 = reinterpret_cast<__nv_bfloat162 const*>(&raw[i]);
        float2 const f0 = __bfloat1622float2(h2[0]), f1 = __bfloat1622float2(h2[1]);
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1)
        {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
        amax = fmaxf(amax, kAmaxFloor);
        float const qs = 448.f / amax;
        uint32_t const lo = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * qs, f0.y * qs), __NV_SATFINITE, __NV_E4M3);
        uint32_t const hi = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * qs, f1.y * qs), __NV_SATFINITE, __NV_E4M3);
        uint8_t* row = p.xq + (q / kKBlocks) * kXRow;
        *reinterpret_cast<uint32_t*>(row + 128 * (q % kKBlocks) + 4 * lane) = lo | (hi << 16);
        if (lane == 0)
        {
            reinterpret_cast<float*>(row + kH)[q % kKBlocks] = 1.f / qs;
        }
    }
    __syncwarp();
    if (lane == 0)
    {
        __threadfence();
        for (int q = c; q < numBlocks; q += numCtas)
        {
            atomicAdd(rowCnt + (q / kKBlocks) * kCntPad, 1);
        }
    }
}

__global__ void __launch_bounds__(kThreads, 1) moeWideKernel(MoeWideParams p)
{
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* ring = smem;
    uint8_t* actRing = smem + kNS * kSlotBytes;
    float* red = reinterpret_cast<float*>(actRing + kNA * kActBytes); // kNEpi x kRed1Floats (FC1 hand-off)
    // prologue tables in the (still unused) act ring: each expert's row mask and first virtual slot
    unsigned* sMask = reinterpret_cast<unsigned*>(actRing);
    int16_t* sExpV = reinterpret_cast<int16_t*>(actRing + kE * 4);

    __shared__ __align__(8) uint64_t full[kNS], empty[kNS], actFull[kNA], actEmpty[kNA], redFull[kNEpi],
        redEmpty[kNEpi];
    __shared__ uint16_t sIds[kMaxM * kTopK];   // each row's experts
    __shared__ float sWts[kMaxM * kTopK];      // and their routing weights
    __shared__ int16_t sVExp[kMaxV];           // expert of each virtual slot (-1 = shared)
    __shared__ uint32_t sVTok[kMaxV];          // its rows, one byte each
    __shared__ uint8_t sVRows[kMaxV];          // how many (bit 7: the expert has more than one pass)
    __shared__ uint16_t sSlotV[kMaxSlots + 1]; // first virtual slot of each slot; sSlotV[U] = V
    __shared__ int sNumSlots, sNumV;
    __shared__ int sWarpTot[kE / 32][2];       // per warp of experts: present experts, their passes
    __shared__ unsigned sParity;

    int const tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t4 = lane % 4;
    int const numRows = p.numRows, numCtas = gridDim.x, c = blockIdx.x;
    int const numSharedPasses = (numRows + kPassRows - 1) / kPassRows;
    int const numSharedTiles = numSharedPasses * kTilesPerExpert;

    if (tid == kProducerWarp * 32)
    {
        for (int i = 0; i < kNS; i++)
        {
            mbarInit(&full[i], 1);
            mbarInit(&empty[i], kCWarps);
        }
        for (int i = 0; i < kNA; i++)
        {
            mbarInit(&actFull[i], 1); // the act warp's arrive.expect_tx (one bulk copy per act)
            mbarInit(&actEmpty[i], kCWarps);
        }
        for (int i = 0; i < kNEpi; i++)
        {
            mbarInit(&redFull[i], kCWarps);
            mbarInit(&redEmpty[i], 1);
        }
        mbarInitFence();
    }

    // ---- producer helpers (producer lane 0 only) ----
    uint64_t const polFirst = evictFirstPolicy();
    uint64_t const polNormal = evictNormalPolicy();
    // stage s: tile j's weights (expert e, -1 = shared), expecting them and `rows` quantized rows
    auto issueFc1Weights = [&](int s, int j, int e, int rows, bool reused)
    {
        int const slot = s % kNS, t = j % kTilesPerExpert;
        uint8_t const* weights = e < 0 ? p.sw31 : p.w31 + static_cast<size_t>(e) * (2 * kI) * kH;
        float const* scales = e < 0 ? p.ss31 : p.s31 + static_cast<size_t>(e) * (2 * kI / 128) * kKBlocks;
        uint8_t* dst = ring + slot * kSlotBytes;
        uint64_t* bar = &full[slot];
        // a tile that other passes of its expert read again stays in L2
        uint64_t const pol = reused ? polNormal : polFirst;
        mbarExpectTx(bar, 8 * kH + kSlotWS + rows * kXRow);
        bulkG2s(dst, weights + static_cast<size_t>(4 * t) * kH, 4 * kH, bar, pol); // up rows 4t .. 4t + 3
        bulkG2s(dst + 4 * kH + kGatePad, weights + static_cast<size_t>(kI + 4 * t) * kH, 4 * kH, bar, pol); // gate rows
        bulkG2s(dst + kSlotW, scales + (t / 32) * kKBlocks, kSlotWS, bar);
    };
    // stage s: the pass's quantized rows (packed row indices, one byte each)
    auto issueFc1Rows = [&](int s, uint32_t toks, int rows)
    {
        int const slot = s % kNS;
        uint8_t* dst = ring + slot * kSlotBytes + kSlotXOff;
        uint64_t* bar = &full[slot];
        for (int jj = 0; jj < rows; jj++)
        {
            int const r = (toks >> (8 * jj)) & 0xff;
            bulkG2s(dst + jj * kXPitch, p.xq + static_cast<size_t>(r) * kXRow, kXRow, bar);
        }
    };
    auto sharedToks = [&](int v)
    {
        uint32_t toks = 0;
        for (int jj = 0; jj < kPassRows; jj++)
        {
            toks |= static_cast<uint32_t>(min(kPassRows * v + jj, 255)) << (8 * jj);
        }
        return toks;
    };

    // The CTA's first stages are its round-robin tiles c + k G below the shared expert's tiles (the shared tiles are
    // all in the round-robin part): their weights go out before the grid-dependency wait, their rows once quantized.
    int numEarly = 0;
    while (numEarly < kNS && c + numEarly * numCtas < numSharedTiles)
    {
        numEarly++;
    }
    if (tid == kProducerWarp * 32)
    {
        for (int k = 0; k < numEarly; k++)
        {
            int const j = c + k * numCtas, v = j / kTilesPerExpert;
            issueFc1Weights(k, j, -1, min(kPassRows, numRows - kPassRows * v), numSharedPasses > 1);
        }
        if (c < kFc2Ctas)
        {
            l2Prefetch(p.sw2 + static_cast<size_t>(c) * (kH * kI / kFc2Ctas), kH * kI / kFc2Ctas);
        }
    }

    cudaGridDependencySynchronize(); // x, logits, bias are produced by the previous kernel

    // ---- prologue: the CTA's blocks quantized and every row's waited for (act warp), every row routed (the other
    // warps), then the slot tables ----
    for (int i = tid; i < kE; i += kThreads)
    {
        sMask[i] = 0u;
    }
    if (warp == kActWarp)
    {
        unsigned e = 0;
        if (lane == 0)
        { // this call's counter set; the CTA's next call uses the other one
            e = p.epoch[c];
            p.epoch[c] = e + 1u;
            sParity = e & 1u;
        }
        e = __shfl_sync(0xffffffffu, e, 0);
        int* const rowCnt = p.cnt + (e & 1u) * (kCntSet * kCntPad) + kMaxV * kCntPad;
        quantizeBlocks(p, lane, rowCnt);
        // every row quantized (lane r waits for row r's blocks): the producer copies rows once past the barriers below
        if (lane < numRows)
        {
            while (ldAcquire(rowCnt + lane * kCntPad) < kKBlocks)
            {
                __nanosleep(64);
            }
        }
        __syncwarp();
    }
    else
    {
        float bs[9];
#pragma unroll
        for (int i = 0; i < 9; i++)
        {
            bs[i] = __ldg(p.bias + lane + 32 * i);
        }
        // rows ri, ri + W, ri + 2 W, ... (W routing warps)
        int const ri = warp < kActWarp ? warp : warp - 1;
#pragma unroll 1
        for (int r = ri; r < numRows; r += kRouteWarps)
        {
            int const rows[1] = {r};
            routeRows<1>(p, rows, lane, bs, sIds, sWts);
        }
    }
    __syncthreads();
    // each expert's rows as a mask
    for (int i = tid; i < numRows * kTopK; i += kThreads)
    {
        atomicOr(&sMask[sIds[i]], 1u << (i / kTopK));
    }
    __syncthreads();
    // slots in ascending expert order after the shared expert, each expert's passes in its first virtual slots: thread
    // e < E takes expert e, block-wide prefix sums of the present experts and of their passes
    {
        int const cntE = tid < kE ? __popc(sMask[tid]) : 0;
        int const passE = (cntE + kPassRows - 1) / kPassRows;
        int const present = cntE > 0 ? 1 : 0;
        int presentIncl = present, passIncl = passE;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            int const a = __shfl_up_sync(0xffffffffu, presentIncl, o);
            int const b = __shfl_up_sync(0xffffffffu, passIncl, o);
            if (lane >= o)
            {
                presentIncl += a;
                passIncl += b;
            }
        }
        if (lane == 31 && warp < kE / 32)
        {
            sWarpTot[warp][0] = presentIncl;
            sWarpTot[warp][1] = passIncl;
        }
        __syncthreads();
        if (tid < kE)
        {
            // exclusive sums, then past the earlier warps
            int presentBase = presentIncl - present, passBase = passIncl - passE;
            for (int w = 0; w < warp; w++)
            {
                presentBase += sWarpTot[w][0];
                passBase += sWarpTot[w][1];
            }
            int const v = numSharedPasses + passBase;
            if (present)
            {
                sExpV[tid] = static_cast<int16_t>(v);
                sSlotV[1 + presentBase] = static_cast<uint16_t>(v);
                for (int q = 0; q < passE; q++)
                {
                    sVExp[v + q] = static_cast<int16_t>(tid);
                    sVRows[v + q] = static_cast<uint8_t>(min(kPassRows, cntE - kPassRows * q) | (passE > 1 ? 0x80 : 0));
                    sVTok[v + q] = 0u;
                }
            }
            if (tid == kE - 1)
            {
                int const numSlotsAll = 1 + presentBase + present, numVAll = v + passE;
                sSlotV[0] = 0;
                sSlotV[numSlotsAll] = static_cast<uint16_t>(numVAll);
                sNumSlots = numSlotsAll;
                sNumV = numVAll;
            }
        }
        if (tid < numSharedPasses)
        {
            sVExp[tid] = -1;
            sVRows[tid]
                = static_cast<uint8_t>(min(kPassRows, numRows - kPassRows * tid) | (numSharedPasses > 1 ? 0x80 : 0));
            sVTok[tid] = sharedToks(tid);
        }
    }
    __syncthreads();
    // each pick's row into its expert's passes, in ascending row order
    for (int i = tid; i < numRows * kTopK; i += kThreads)
    {
        int const e = sIds[i], r = i / kTopK;
        int const pos = __popc(sMask[e] & ((1u << r) - 1u));
        int const v = sExpV[e] + pos / kPassRows;
        reinterpret_cast<uint8_t*>(sVTok)[v * 4 + pos % kPassRows] = static_cast<uint8_t>(r);
    }
    __syncthreads();

    // ---- the CTA's schedule ----
    int const numSlots = sNumSlots, numV = sNumV;
    int* const cnt = p.cnt + sParity * (kCntSet * kCntPad);
    int const numFc1Tiles = numV * kTilesPerExpert;
    int const nf = numCtas - kFc2Ctas;
    int const tl = max(numFc1Tiles - max(nf * numSlots / 2 - kTailMargin, 0), numSharedTiles);
    int const nm = c < tl ? (tl - 1 - c) / numCtas + 1 : 0;
    int const ft = c - kFc2Ctas; // rank among the FC1-only CTAs
    int const nt = (ft >= 0 && tl + ft < numFc1Tiles) ? (numFc1Tiles - 1 - tl - ft) / nf + 1 : 0;
    int const n1 = nm + nt;
    auto tileOf = [&](int k) { return k < nm ? c + k * numCtas : tl + ft + (k - nm) * nf; };
    int const row0 = c < kFc2Ctas ? 32 * c : 0;
    int const n2 = c < kFc2Ctas ? 32 : 0;
    int const numFc2Stages = n2 > 0 ? (numSlots + 1) / 2 : 0;
    int const rb0 = row0 >> 7;

    if (warp == kProducerWarp)
    {
        // the weights of the CTA's first ring of stages need no rows
        int const pre = min(kNS, n1);
        if (lane == 0)
        {
            for (int s = numEarly; s < pre; s++)
            {
                int const j = tileOf(s), v = j / kTilesPerExpert;
                issueFc1Weights(s, j, sVExp[v], sVRows[v] & 0x7f, (sVRows[v] & 0x80) != 0);
            }
        }
        // ===== producer: the CTA's FC1 stages, then its FC2 stages (two experts each) =====
        if (lane == 0)
        {
            // every row is quantized (the act warp acquired that before the prologue's barriers): made visible to the
            // async proxy
            fenceProxyAsyncGlobal();
            for (int k = 0; k < pre; k++)
            {
                int const v = tileOf(k) / kTilesPerExpert;
                issueFc1Rows(k, sVTok[v], sVRows[v] & 0x7f);
            }
#pragma unroll 1
            for (int s = pre; s < n1 + numFc2Stages; s++)
            {
                int const slot = s % kNS;
                if (s >= kNS)
                {
                    mbarWait(&empty[slot], ((s / kNS) - 1) & 1);
                }
                if (s < n1)
                {
                    int const j = tileOf(s), v = j / kTilesPerExpert;
                    int const rows = sVRows[v] & 0x7f;
                    issueFc1Weights(s, j, sVExp[v], rows, (sVRows[v] & 0x80) != 0);
                    issueFc1Rows(s, sVTok[v], rows);
                }
                else
                {
                    int const pr = s - n1;
                    uint8_t* dst = ring + slot * kSlotBytes;
                    uint64_t* bar = &full[slot];
                    int const ne = (2 * pr + 1 < numSlots) ? 2 : 1;
                    mbarExpectTx(bar, ne * (n2 * 512 + 16));
#pragma unroll 1
                    for (int i = 0; i < ne; i++)
                    {
                        int const e = sVExp[sSlotV[2 * pr + i]];
                        uint8_t const* weights = (e < 0 ? p.sw2 : p.w2 + static_cast<size_t>(e) * kH * kI)
                            + static_cast<size_t>(row0) * kI;
                        float const* scales = (e < 0 ? p.ss2 : p.s2 + static_cast<size_t>(e) * kKBlocks * (kI / 128))
                            + rb0 * (kI / 128);
                        bulkG2s(dst + i * kFc2Pitch, weights, n2 * 512, bar, polFirst);
                        bulkG2s(dst + kSlotW + i * 32, scales, 16, bar);
                    }
                }
            }
        }
        __syncwarp();
    }
    else if (warp == kActWarp)
    {
        // the other counter set (used by the previous call, used again by the next one) back to zero
        if (c == 0)
        {
            for (int i = lane; i < kCntSet; i += 32)
            {
                p.cnt[(sParity ^ 1u) * (kCntSet * kCntPad) + i * kCntPad] = 0;
            }
        }
        // ===== act loader: lanes poll the counters of the next 32 passes =====
        if (n2 > 0)
        {
            uint32_t ready = 0u;  // bit l: pass base + l is complete
            uint32_t fenced = 0u; // bit l: and the async proxy sees its activation
            int base = 0;
#pragma unroll 1
            for (int v = 0; v < numV; v++)
            {
                if (v - base == 32)
                {
                    base += 32;
                    ready = 0u;
                    fenced = 0u;
                }
                if (!((fenced >> (v - base)) & 1u))
                {
#pragma unroll 1
                    while (!((ready >> (v - base)) & 1u))
                    {
                        int const mine = base + lane;
                        bool const ok = mine < numV && !((ready >> lane) & 1u)
                            && ldAcquire(cnt + mine * kCntPad) >= kTilesPerExpert;
                        ready |= __ballot_sync(0xffffffffu, ok);
                        __syncwarp();
                        if (!((ready >> (v - base)) & 1u))
                        {
                            __nanosleep(128);
                        }
                    }
                    // the lanes that saw counters complete acquired them, __syncwarp orders that before lane 0; the
                    // generic-proxy act stores of the other CTAs' epilogues are then made visible to the async proxy,
                    // once for every pass acquired so far
                    if (lane == 0)
                    {
                        fenceProxyAsyncGlobal();
                    }
                    fenced = ready;
                }
                int const as = v % kNA;
                if (v >= kNA)
                {
                    mbarWait(&actEmpty[as], ((v / kNA) - 1) & 1);
                }
                if (lane == 0)
                {
                    mbarExpectTx(&actFull[as], kActBytes);
                    bulkG2s(
                        actRing + as * kActBytes, p.act + static_cast<size_t>(v) * kActBytes, kActBytes, &actFull[as]);
                }
                __syncwarp();
            }
        }
    }
    else if (warp >= kEpiWarp)
    {
        // ===== FC1 epilogue: sum the warps' K slices, clamped SwiGLU, times the routing weight, publish =====
        int const ew = warp - kEpiWarp;
#pragma unroll 1
        for (int k = ew; k < n1; k += kNEpi)
        {
            int const j = tileOf(k), v = j / kTilesPerExpert, t = j % kTilesPerExpert;
            int const rb = k % kNEpi;
            int const e = sVExp[v], rows = sVRows[v] & 0x7f;
            uint32_t const toks = sVTok[v];
            mbarWait(&redFull[rb], (k / kNEpi) & 1);
            float const* rd = red + rb * kRed1Floats;
            // lane (g < 4, t4 < 2): output row 4 t + g, pass rows 2 t4 and 2 t4 + 1; up and gate = MMA rows 2 g and
            // 2 g + 1
            float up[2] = {0.f, 0.f}, gate[2] = {0.f, 0.f};
            bool const mine = g < 4 && t4 < 2;
            if (mine)
            {
#pragma unroll
                for (int w = 0; w < kCWarps; w++)
                {
                    float2 const vu = *reinterpret_cast<float2 const*>(rd + (w * 16 + (2 * g) * 2 + t4) * 2);
                    float2 const vg = *reinterpret_cast<float2 const*>(rd + (w * 16 + (2 * g + 1) * 2 + t4) * 2);
                    up[0] += vu.x;
                    up[1] += vu.y;
                    gate[0] += vg.x;
                    gate[1] += vg.y;
                }
            }
            __syncwarp();
            if (lane == 0)
            {
                mbarArrive(&redEmpty[rb]);
            }
            if (mine)
            {
#pragma unroll
                for (int cc = 0; cc < 2; cc++)
                {
                    int const jj = 2 * t4 + cc;
                    if (jj < rows)
                    {
                        int const r = (toks >> (8 * jj)) & 0xff;
                        float wt = 1.f;
                        if (e >= 0)
                        {
#pragma unroll
                            for (int q = 0; q < kTopK; q++)
                            {
                                wt = sIds[r * kTopK + q] == e ? sWts[r * kTopK + q] : wt;
                            }
                        }
                        float const gv = fminf(gate[cc], p.limit);
                        float const uu = fminf(fmaxf(up[cc], -p.limit), p.limit);
                        float const act = gv / (1.f + expf(-gv)) * uu * wt * p.actScale;
                        // e4m3 hi + lo: hi = e4m3(act), lo = e4m3(16 (act - hi)), |16 (act - hi)| <= |hi|
                        __nv_fp8_storage_t const hi = __nv_cvt_float_to_fp8(act, __NV_SATFINITE, __NV_E4M3);
                        float const hiF = __half2float(__half(__nv_cvt_fp8_to_halfraw(hi, __NV_E4M3)));
                        uint8_t* dst = p.act + static_cast<size_t>(v) * kActBytes + jj * kActRow + 4 * t + g;
                        dst[0] = hi;
                        dst[kActLoOff] = __nv_cvt_float_to_fp8(16.f * (act - hiF), __NV_SATFINITE, __NV_E4M3);
                    }
                }
            }
            __syncwarp();
            if (lane == 0)
            {
                redReleaseAdd(cnt + v * kCntPad, 1);
            }
        }
    }
    else
    {
        // ===== consumers =====
        int s = 0;
        // ---- FC1: a tile = 4 up + 4 gate rows over all of H, MMA rows 2 i / 2 i + 1 = up / gate row i; warp = K
        // [256 warp, +256) of each half ----
        int const hx = t4 >> 1;      // K half of this lane's useful products
        int const jA = 2 * (t4 & 1); // and their pass rows jA, jA + 1
#pragma unroll 1
        for (int k = 0; k < n1; k++, s++)
        {
            int const slot = s % kNS;
            mbarWait(&full[slot], (s / kNS) & 1);
            uint8_t const* base = ring + slot * kSlotBytes;
            float const* sc1 = reinterpret_cast<float const*>(base + kSlotW) + ((g & 1) ? 4 * kKBlocks : 0);
            uint8_t const* wrow = base + (g & 1) * (4 * kH + kGatePad) + (g >> 1) * kH + 256 * warp + 16 * t4;
            uint8_t const* xrow = base + kSlotXOff + (g & 3) * kXPitch + 2048 * (g >> 2) + 256 * warp + 16 * t4;
            uint8_t const* xsc = base + kSlotXOff + kH; // row j's scales at j * kXPitch
            uint4 wl[4], wh[4], xv[4];
#pragma unroll
            for (int kb = 0; kb < 4; kb++)
            {
                wl[kb] = *reinterpret_cast<uint4 const*>(wrow + 64 * kb);
                wh[kb] = *reinterpret_cast<uint4 const*>(wrow + 2048 + 64 * kb);
                xv[kb] = *reinterpret_cast<uint4 const*>(xrow + 64 * kb);
            }
            // per 128-wide K block kc: the weight scale times the scales of this lane's two pass rows
            float sa[2], sb[2];
#pragma unroll
            for (int kc = 0; kc < 2; kc++)
            {
                int const kblk = 16 * hx + 2 * warp + kc;
                float const ws = sc1[kblk];
                sa[kc] = ws * reinterpret_cast<float const*>(xsc + jA * kXPitch)[kblk];
                sb[kc] = ws * reinterpret_cast<float const*>(xsc + (jA + 1) * kXPitch)[kblk];
            }
            __syncwarp();
            if (lane == 0)
            {
                mbarArrive(&empty[slot]);
            }
            float blk[2][4];
#pragma unroll
            for (int kc = 0; kc < 2; kc++)
            {
#pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    blk[kc][i] = 0.f;
                }
#pragma unroll
                for (int kb = 2 * kc; kb < 2 * kc + 2; kb++)
                {
#pragma unroll
                    for (int ch = 0; ch < 2; ch++)
                    {
                        mmaE4m3(blk[kc], word(wl[kb], 2 * ch), word(wh[kb], 2 * ch), word(wl[kb], 2 * ch + 1),
                            word(wh[kb], 2 * ch + 1), word(xv[kb], 2 * ch), word(xv[kb], 2 * ch + 1));
                    }
                }
            }
            // lane t4 < 2: row g x pass rows 2 t4 + {0, 1} at K half 0 (c0, c1); t4 >= 2: K half 1 (c2, c3)
            float acc[2] = {0.f, 0.f};
#pragma unroll
            for (int kc = 0; kc < 2; kc++)
            {
                float const v0 = t4 < 2 ? blk[kc][0] : blk[kc][2];
                float const v1 = t4 < 2 ? blk[kc][1] : blk[kc][3];
                acc[0] = fmaf(v0, sa[kc], acc[0]);
                acc[1] = fmaf(v1, sb[kc], acc[1]);
            }
            acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 2);
            acc[1] += __shfl_xor_sync(0xffffffffu, acc[1], 2);
            // hand the tile's partial sums to the epilogue warp: red[warp][g * 2 + t4][2]
            int const rb = k % kNEpi;
            if (k >= kNEpi)
            {
                mbarWait(&redEmpty[rb], ((k / kNEpi) - 1) & 1);
            }
            float* rd = red + rb * kRed1Floats;
            if (t4 < 2)
            {
                *reinterpret_cast<float2*>(rd + (warp * 16 + g * 2 + t4) * 2) = make_float2(acc[0], acc[1]);
            }
            __syncwarp();
            if (lane == 0)
            {
                mbarArrive(&redFull[rb]);
            }
        }
        if (n2 > 0)
        {
            // ---- FC2: warp = K part kp = [64 warp, 64 warp + 64) of I, both m-tiles (the CTA's rows 0..15, 16..31);
            // per-warp accumulators [row][32 output rows] in the ring slots' row parts, free once every consumer is
            // past its FC1 stages ----
            consumerSync();
            int const kp = warp, kq = kp >> 1; // kq: its 128-wide K block
            float* accW = reinterpret_cast<float*>(ring + (warp >> 1) * kSlotBytes + kSlotXOff)
                + (warp & 1) * (kMaxM * kAccPitch);
            for (int i = lane; i < numRows * kAccPitch; i += 32)
            {
                accW[i] = 0.f;
            }
            __syncwarp();
            int v = 0; // the next pass, in slot order
#pragma unroll 1
            for (int pr = 0; pr < numFc2Stages; pr++, s++)
            {
                int const slot = s % kNS;
                int const ne = (2 * pr + 1 < numSlots) ? 2 : 1;
                mbarWait(&full[slot], (s / kNS) & 1);
                uint8_t const* base = ring + slot * kSlotBytes;
                float const* sc2 = reinterpret_cast<float const*>(base + kSlotW);
                uint4 wg[2][2], wg8[2][2];
                float s2v[2];
#pragma unroll
                for (int i = 0; i < 2; i++)
                {
                    uint8_t const* wr = base + i * kFc2Pitch + g * 512 + kp * 64 + 16 * t4;
#pragma unroll
                    for (int mt = 0; mt < 2; mt++)
                    {
                        wg[i][mt]
                            = i < ne ? *reinterpret_cast<uint4 const*>(wr + mt * 16 * 512) : make_uint4(0, 0, 0, 0);
                        wg8[i][mt] = i < ne ? *reinterpret_cast<uint4 const*>(wr + (mt * 16 + 8) * 512)
                                            : make_uint4(0, 0, 0, 0);
                    }
                    s2v[i] = i < ne ? sc2[i * 8 + kq] * p.actScaleInv : 0.f;
                }
                __syncwarp();
                if (lane == 0)
                {
                    mbarArrive(&empty[slot]);
                }
#pragma unroll
                for (int i = 0; i < 2; i++)
                {
                    if (i >= ne)
                    {
                        break;
                    }
                    int const vEnd = sSlotV[2 * pr + i + 1];
#pragma unroll 1
                    for (; v < vEnd; v++)
                    {
                        int const as = v % kNA;
                        mbarWait(&actFull[as], (v / kNA) & 1);
                        // B column g: pass row g / 2, its hi (g even) or lo (g odd) part
                        uint4 const bv = *reinterpret_cast<uint4 const*>(
                            actRing + as * kActBytes + (g >> 1) * kActRow + (g & 1) * kActLoOff + kp * 64 + 16 * t4);
                        __syncwarp();
                        if (lane == 0)
                        {
                            mbarArrive(&actEmpty[as]);
                        }
                        float bh[2][4] = {};
#pragma unroll
                        for (int ch = 0; ch < 2; ch++)
                        {
#pragma unroll
                            for (int mt = 0; mt < 2; mt++)
                            {
                                mmaE4m3(bh[mt], word(wg[i][mt], 2 * ch), word(wg8[i][mt], 2 * ch),
                                    word(wg[i][mt], 2 * ch + 1), word(wg8[i][mt], 2 * ch + 1), word(bv, 2 * ch),
                                    word(bv, 2 * ch + 1));
                            }
                        }
                        // lane (g, t4): pass row t4, output rows g (c0 hi, c1 lo) and g + 8 (c2 hi, c3 lo)
                        if (t4 < (sVRows[v] & 0x7f))
                        {
                            int const r = (sVTok[v] >> (8 * t4)) & 0xff;
#pragma unroll
                            for (int mt = 0; mt < 2; mt++)
                            {
                                accW[r * kAccPitch + mt * 16 + g] += (bh[mt][0] + 0.0625f * bh[mt][1]) * s2v[i];
                                accW[r * kAccPitch + mt * 16 + g + 8] += (bh[mt][2] + 0.0625f * bh[mt][3]) * s2v[i];
                            }
                        }
                    }
                }
            }
            // sum the 8 K parts (fixed order)
            consumerSync();
            for (int idx = tid; idx < numRows * kMaxRows2; idx += kConsumers)
            {
                int const r = idx / kMaxRows2, col = idx % kMaxRows2;
                float sum = 0.f;
#pragma unroll
                for (int q = 0; q < kCWarps; q++)
                {
                    float const* aq = reinterpret_cast<float const*>(ring + (q >> 1) * kSlotBytes + kSlotXOff)
                        + (q & 1) * (kMaxM * kAccPitch);
                    sum += aq[r * kAccPitch + col];
                }
                p.out[static_cast<size_t>(r) * kH + row0 + col] = __float2bfloat16(sum);
            }
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

constexpr int kEpochSlots = 1024; // per-CTA call epochs, indexed by blockIdx.x
static_assert(kMaxCtas <= kEpochSlots, "every CTA of the largest grid has a call epoch");

// The workspace: the quantized rows, the passes' activations, the two counter sets, the call epochs.
constexpr int64_t kXqOffset = 0;
constexpr int64_t kActOffset = kXqOffset + int64_t{kMaxM} * kXRow;
constexpr int64_t kCntOffset = kActOffset + int64_t{kMaxV} * kActBytes;
constexpr int64_t kEpochOffset = kCntOffset + int64_t{2} * kCntSet * kCntPad * sizeof(int);
static_assert(kEpochOffset + int64_t{kEpochSlots} * sizeof(unsigned) == kDecodeMoeWideWorkspaceBytes,
    "kDecodeMoeWideWorkspaceBytes is the workspace's layout");
static_assert(kActOffset % 128 == 0 && kCntOffset % 128 == 0 && kEpochOffset % 128 == 0,
    "every part of the workspace starts on a 128-byte boundary (bulk copies, counters 256 B apart)");
static_assert(kDecodeMoeWideWorkspaceAlignment % 128 == 0, "the workspace's alignment keeps its parts aligned");

} // namespace

cudaError_t decodeMoeWide(DecodeMoeArgs const& args, void* workspace, cudaStream_t stream)
{
    // Per device, set by the first call that passes the checks: the grid.
    constexpr int kMaxDevices = 64;
    static int grids[kMaxDevices] = {};
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess)
    {
        return err;
    }
    if (dev >= kMaxDevices)
    {
        return cudaErrorNotSupported;
    }
    if (grids[dev] == 0)
    {
        int numSms = 0;
        int ctasPerSm = 0;
        err = cudaDeviceGetAttribute(&numSms, cudaDevAttrMultiProcessorCount, dev);
        if (err == cudaSuccess)
        {
            err = cudaFuncSetAttribute(moeWideKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        }
        if (err == cudaSuccess)
        {
            err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctasPerSm, moeWideKernel, kThreads, kSmem);
        }
        if (err != cudaSuccess)
        {
            return err;
        }
        // Precondition: every CTA of the grid is resident at once (see the top of the file). The grid is kFc2Ctas CTAs
        // with FC2 rows plus at least kMinFc1OnlyCtas without, one per SM but kReservedSms, at most kMaxCtas.
        int const usableSms = numSms - kReservedSms;
        if (usableSms < kFc2Ctas + kMinFc1OnlyCtas)
        {
            return cudaErrorNotSupported;
        }
        int const grid = usableSms < kMaxCtas ? usableSms : kMaxCtas;
        if (ctasPerSm * numSms < grid)
        {
            return cudaErrorCooperativeLaunchTooLarge;
        }
        grids[dev] = grid;
    }
    if (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % kDecodeMoeWideWorkspaceAlignment != 0)
    {
        return cudaErrorInvalidValue;
    }
    float const maxAct = args.limit * args.limit * (args.scaling > 1.f ? args.scaling : 1.f);
    if (args.rows < 1 || args.rows > kMaxM || !(args.limit > 0.f && maxAct <= kDecodeMoeWideMaxActivation))
    {
        return cudaErrorInvalidValue;
    }
    // the activation's bound times the largest power of 2 that keeps it within e4m3
    float const actScale = ldexpf(1.f, ilogbf(static_cast<float>(kDecodeMoeWideMaxActivation) / maxAct));
    uint8_t* const ws = static_cast<uint8_t*>(workspace);
    MoeWideParams p{static_cast<__nv_bfloat16 const*>(args.x), args.logits, args.bias, args.w31, args.s31, args.sw31,
        args.ss31, args.w2, args.s2, args.sw2, args.ss2, ws + kXqOffset, ws + kActOffset,
        reinterpret_cast<int*>(ws + kCntOffset), reinterpret_cast<unsigned*>(ws + kEpochOffset),
        static_cast<__nv_bfloat16*>(args.out), args.scaling, args.limit, actScale, 1.f / actScale, args.rows};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grids[dev]);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = kSmem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = args.pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, moeWideKernel, p);
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
