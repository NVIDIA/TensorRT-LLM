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

#include "mistral_large4/mistral_large_4_nvfp4__sm_107__tp/csrc/ml4Tp4Iss.h"
#include "tensorrt_llm/common/envUtils.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::mistral_large4::tp4
{
namespace
{

constexpr int32_t kThreads = 1024;
static_assert(kThreads / 32 == 32, "block scans assume 32 warps");
constexpr uint32_t kFull = 0xFFFFFFFFu;
constexpr uint32_t kEmpty = 0xFFFFFFFFu;
constexpr int32_t kSmallRank = 64;
constexpr int32_t kPreRow = kGroupBins + 4; // 32 + 1 suffix sums padded to 16B (9 uint4s)
constexpr int32_t kStageCap = 8192;         // uint16 entries (>= kTopK + kBoundaryCap = 6144)
constexpr int32_t kStageWords = kStageCap / 2;
constexpr int32_t kTailShard = kAlignment;
constexpr uint64_t kDefaultTimeoutNs = 120'000'000'000ULL;

enum Mode : int32_t
{
    kModeIdentity = 0,
    kModeFull = 1,
    kModeTies = 2,
    kModeCand = 3,
    kModeNext = 4
};

enum CutSlot : int32_t
{
    kCutBin = 0,
    kCutAboveAll = 1,
    kCutBinAll = 2,
    kCutAboveLow = 3,
    kCutGroup = 4,
    kCutGroupAbove = 5,
    kCutGroupAboveLow = 6,
    kCutBndRankOff = 7,
    kCutTiesOff = 8,
    kCutTakeRank = 9
};

enum OffsSlot : int32_t
{
    kOffsOut = 0,
    kOffsBnd = 1,
    kOffsTake = 2,
    kOffsBndCta = 3,
    kOffsAboveCta = 4,
    kOffsTailSel = 5
};

enum MiscSlot : int32_t
{
    kMiscLevelBin = 0, // [3]
    kMiscSmallCount = 4,
    kMiscBucketBin = 5,
    kMiscRec = 6,       // [3]
    kMiscLevelGroup = 9 // [3]
};

enum MbarSlot : int32_t
{
    kMbarHist = 0,      // [3]
    kMbarPre = 3,       // [3]
    kMbarLocCoarse = 6, // [3]
    kMbarLocCut = 9     // [3]
};

template <int32_t kCtas>
struct ClusterLayout
{
    static_assert(kCtas == 4 || kCtas == 8, "supported portable cluster dimensions");
    static constexpr int32_t kLog2Ctas = kCtas == 8 ? 3 : 2;
    static constexpr int32_t kVecs = 8; // 8 float4 per thread: 32 keys/thread = 32,768 keys/CTA
    static constexpr int32_t kKeysPerThread = 4 * kVecs;
    static constexpr int32_t kBaseKeysPerCta = kKeysPerThread * kThreads;
    static constexpr int32_t kTailKeysPerCta = kTailShard / kCtas;
    static constexpr int32_t kTailVecsPerCta = kTailKeysPerCta / 4;
    static constexpr int32_t kKeysPerCta = kBaseKeysPerCta + kTailKeysPerCta;
    static constexpr int32_t kBaseSmemShard = kCtas * kBaseKeysPerCta; // 262,144 (C=8) or 131,072 (C=4)
    static constexpr int32_t kMaxSmemShard = kBaseSmemShard + kTailShard;
    static constexpr bool kAllowStreaming = (kMaxShard > kMaxSmemShard);
    static constexpr int32_t kOutPerCta = kTopK / kCtas;
    static constexpr uint64_t kArrivalStep = 8ULL / static_cast<uint64_t>(kCtas);

    static constexpr int32_t kSmemHist = 0;
    static constexpr int32_t kSmemSuff = kSmemHist + kBins;
    static constexpr int32_t kSmemKeys = kSmemSuff + kBins + 4;
    static constexpr int32_t kSmemStage = kSmemKeys + kKeysPerCta;
    static constexpr int32_t kSmemRHist = kSmemStage + kStageWords;
    static constexpr int32_t kSmemSlots = kSmemRHist + kBins;
    static constexpr int32_t kSmemFine = kSmemSlots + kBins;
    static constexpr int32_t kSmemGsum = kSmemFine + kRanks * kGroupBins;
    static constexpr int32_t kSmemPre = kSmemGsum + 2 * kMaxGroups;
    static constexpr int32_t kSmemWs = kSmemPre + kLevels * kCtas * kPreRow;
    static constexpr int32_t kSmemRed = kSmemWs + 256;
    static constexpr int32_t kSmemCut = kSmemRed + (kBins / kCtas + 16);
    static constexpr int32_t kSmemOffs = kSmemCut + 32;
    static constexpr int32_t kSmemMisc = kSmemOffs + 8;
    static constexpr int32_t kSmemSmall = kSmemMisc + 16;
    static constexpr int32_t kSmemBar = kSmemSmall + 2 * kSmallRank;
    static constexpr int32_t kSmemWords = kSmemBar + 32;
    static constexpr size_t kSmemBytes = static_cast<size_t>(kSmemWords) * sizeof(uint32_t);

    static_assert(kSmemKeys % 4 == 0 && kSmemStage % 4 == 0 && kSmemSlots % 4 == 0 && kSmemFine % 4 == 0
            && kSmemPre % 4 == 0 && kSmemWs % 4 == 0 && kSmemRed % 4 == 0 && kSmemCut % 4 == 0 && kSmemBar % 2 == 0,
        "aligned shared memory regions");
    static_assert(kSmemBytes <= 227 * 1024, "SMEM must fit inside SM107 opt-in carveout");
    static_assert(kTopK <= kStageWords, "stage fits kTopK selected tokens");
    static_assert(kKeysPerCta <= 65536, "16-bit bucket indices cover full CTA keys");
};

static_assert(ClusterLayout<8>::kMaxSmemShard == kMaxShard, "C=8 covers full TP4 1M+8 shard in SMEM");
static_assert(ClusterLayout<4>::kBaseSmemShard >= kMaxLocalBypass, "C=4 covers local bypass in SMEM");

__device__ int gFailReported = 0;

__device__ __forceinline__ int32_t shardWidth(int32_t length, int32_t bypass)
{
    constexpr int32_t kSpan = kRanks * kAlignment;
    return length <= bypass ? length : ((length + kSpan - 1) / kSpan) * kAlignment;
}

__device__ __forceinline__ int32_t levelShift(int32_t level)
{
    return level == 0 ? 21 : (level == 1 ? 10 : 0);
}

__device__ __forceinline__ int32_t levelBits(int32_t level)
{
    return level == 2 ? 10 : 11;
}

__device__ __forceinline__ uint32_t orderedKeyBits(uint32_t bits)
{
    constexpr uint32_t kSign = 1u << 31;
    uint32_t const k = (bits & kSign) ? ~bits : (bits | kSign);
    // Clamp 0x7FFFFFFF -> 0xFFFFFFFE to match hist_topk.py:ordered_keys and avoid kEmpty collision.
    return k < kEmpty ? k : kEmpty - 1u;
}

__device__ __forceinline__ uint32_t nibbleCount(uint32_t mask, int32_t k)
{
    return static_cast<uint32_t>(__popc((mask >> (4 * k)) & 0xFu));
}

__device__ __forceinline__ int32_t lowBit(uint32_t m)
{
    return static_cast<int32_t>(__ffs(static_cast<int32_t>(m))) - 1;
}

__device__ __forceinline__ uint64_t globalTimer()
{
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__device__ __forceinline__ void fenceAcquireSys()
{
    asm volatile("fence.acquire.sys;" ::: "memory");
}

__device__ __forceinline__ void fenceReleaseSys()
{
    asm volatile("fence.release.sys;" ::: "memory");
}

__device__ __forceinline__ void fenceAcqRelSys()
{
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void fenceAcqRelGpu()
{
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ uint4 ldRelaxedSysV4(uint32_t const* p)
{
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 ldRelaxedGpuV4(uint32_t const* p)
{
    uint4 v;
    asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ldRelaxedGpuU32(uint32_t const* p)
{
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t ldRelaxedGpuU64(uint64_t const* p)
{
    uint64_t v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void stRelaxedGpuU32(uint32_t* p, uint32_t v)
{
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void stRelaxedGpuV2(uint32_t* p, uint32_t a, uint32_t b)
{
    asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(a), "r"(b) : "memory");
}

__device__ __forceinline__ void atomAddRelaxedGpuU64(uint64_t* p, uint64_t val)
{
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(p), "l"(val) : "memory");
}

__device__ __forceinline__ void stGlobal1(uint32_t* p, uint32_t v)
{
    asm volatile("st.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void stGlobal4(uint32_t* p, uint4 v)
{
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void multimemSt1(uint32_t* mc, uint32_t v)
{
    asm volatile("multimem.st.relaxed.sys.global.b32 [%0], %1;" ::"l"(mc), "r"(v) : "memory");
}

__device__ __forceinline__ void multimemSt2(uint32_t* mc, uint32_t a, uint32_t b)
{
    uint64_t const pair = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32);
    asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;" ::"l"(mc), "l"(pair) : "memory");
}

__device__ __forceinline__ void multimemSt4(uint32_t* mc, uint4 v)
{
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(mc), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint64_t createEvictFirstPolicy()
{
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void stEvictFirstV4(uint32_t* p, uint4 v, uint64_t policy)
{
    asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
                 "r"(v.w), "l"(policy)
                 : "memory");
}

__device__ __forceinline__ void clusterArriveRelaxed()
{
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void clusterArriveRelease()
{
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void clusterWait()
{
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t smemAddr(void const* ptr)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t peerAddr(uint32_t addr, int32_t rank)
{
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}

__device__ __forceinline__ void barInit(uint32_t bar, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void barArriveExpect(uint32_t bar, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void barWait(uint32_t bar, uint32_t parity)
{
    asm volatile(
        "{\n"
        ".reg .pred done;\n"
        "TP4_MBAR_WAIT_%=:\n"
        "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 done, [%0], %1;\n"
        "@!done bra TP4_MBAR_WAIT_%=;\n"
        "}\n" ::"r"(bar),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ void fenceBarInit()
{
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void pushV4(uint32_t remote, uint4 v, uint32_t remoteBar)
{
    asm volatile(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(remote),
        "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(remoteBar)
        : "memory");
}

__device__ __forceinline__ void barSyncNamed(int32_t barId, int32_t count)
{
    asm volatile("bar.sync %0, %1;" ::"r"(barId), "r"(count) : "memory");
}

__device__ __forceinline__ int64_t histOff(int32_t buf, int32_t level, int32_t row, int32_t rank)
{
    return int64_t{buf} * kBufferWords + (int64_t{level} * kRows + row) * kRanks * kHistWords
        + int64_t{rank} * kHistWords;
}

__device__ __forceinline__ int64_t outOff(int32_t buf, int32_t row)
{
    return int64_t{buf} * kBufferWords + int64_t{kLevels} * kHistRegionWords + int64_t{row} * kTopK;
}

__device__ __forceinline__ int64_t bndOff(int32_t buf, int32_t row)
{
    return int64_t{buf} * kBufferWords + int64_t{kLevels} * kHistRegionWords + kOutRegionWords
        + int64_t{row} * kBoundaryCap * 2;
}

struct WaitCtx
{
    int32_t* state;
    uint64_t timeoutNs;
    int32_t rank;
    int32_t row;
};

__device__ __noinline__ void abortKernel(WaitCtx const& w, int32_t what)
{
    if (w.state != nullptr)
    {
        atomicExch(&w.state[0], what);
    }
    if (atomicCAS(&gFailReported, 0, 1) == 0)
    {
        printf("[ml4_tp4_iss] rank=%d row=%d failure code=%d\n", w.rank, w.row, what);
    }
    fenceAcqRelSys();
    __trap();
}

__device__ __noinline__ void failPrepare(int32_t rank, int32_t seq, int32_t phase)
{
    if (atomicCAS(&gFailReported, 0, 1) == 0)
    {
        printf("[ml4_tp4_iss] prepare failure rank=%d seq=%d phase=%d\n", rank, seq, phase);
    }
    fenceAcqRelSys();
    __trap();
}

struct PollClock
{
    uint64_t start = 0;
    uint32_t iter = 0;

    __device__ __forceinline__ void tick(WaitCtx const& w, int32_t what)
    {
        if ((++iter & 255u) == 0u)
        {
            uint64_t const now = globalTimer();
            if (start == 0)
            {
                start = now;
            }
            else if (now - start > w.timeoutNs)
            {
                abortKernel(w, what);
            }
        }
    }
};

__device__ __forceinline__ bool anyEmpty(uint4 v, int32_t valid)
{
    return (valid > 0 && v.x == kEmpty) || (valid > 1 && v.y == kEmpty) || (valid > 2 && v.z == kEmpty)
        || (valid > 3 && v.w == kEmpty);
}

__device__ __forceinline__ uint4 pollVec(uint32_t const* p, int32_t valid, WaitCtx const& wc, int32_t what)
{
    uint4 v = ldRelaxedSysV4(p);
    PollClock clk;
    while (anyEmpty(v, valid))
    {
        clk.tick(wc, what);
        v = ldRelaxedSysV4(p);
    }
    return v;
}

__global__ void prepareKernel(ShardParams p)
{
    int32_t const b = static_cast<int32_t>(blockIdx.x);
    int32_t const length = max(p.lengths[b], 0);
    if (length > kMaxLength || (length + p.pageSize - 1) / p.pageSize > p.width)
    {
        failPrepare(p.rank, b, -1);
    }
    int32_t const width = shardWidth(length, p.bypass);
    int32_t const start = length > p.bypass ? p.rank * width : 0;
    // The MQA contract defines only ctx - nextN + i + 1 scores on row i. Include up to
    // nextN - 1 real keys beyond the shard so even row zero sees its entire owned prefix.
    int32_t const context = max(0, min(length - start, width + p.nextN - 1));
    int32_t const pages = (context + p.pageSize - 1) / p.pageSize;
    if (pages > p.columns)
    {
        failPrepare(p.rank, b, -2);
    }
    if (threadIdx.x == 0)
    {
        p.contexts[b] = max(context, 1);
    }
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < p.columns; j += static_cast<int32_t>(blockDim.x))
    {
        p.table[int64_t{b} * p.columns + j] = j < pages ? p.pages[int64_t{b} * p.stride + start / p.pageSize + j] : 0;
    }
}

template <int32_t N>
__device__ __forceinline__ void blockExclusiveScanN(
    uint32_t const (&v)[N], uint32_t* ws, uint32_t (&pre)[N], uint32_t (&tot)[N])
{
    int32_t const lane = static_cast<int32_t>(threadIdx.x) & 31;
    int32_t const warp = static_cast<int32_t>(threadIdx.x) >> 5;
    uint32_t x[N];
#pragma unroll
    for (int32_t n = 0; n < N; ++n)
    {
        x[n] = v[n];
    }
#pragma unroll
    for (int32_t o = 1; o < 32; o <<= 1)
    {
#pragma unroll
        for (int32_t n = 0; n < N; ++n)
        {
            uint32_t const y = __shfl_up_sync(kFull, x[n], o);
            if (lane >= o)
            {
                x[n] += y;
            }
        }
    }
    if (lane == 31)
    {
#pragma unroll
        for (int32_t n = 0; n < N; ++n)
        {
            ws[32 * n + warp] = x[n];
        }
    }
    __syncthreads();
    uint32_t w[N];
    uint32_t y[N];
#pragma unroll
    for (int32_t n = 0; n < N; ++n)
    {
        w[n] = ws[32 * n + lane];
        y[n] = w[n];
    }
#pragma unroll
    for (int32_t o = 1; o < 32; o <<= 1)
    {
#pragma unroll
        for (int32_t n = 0; n < N; ++n)
        {
            uint32_t const z = __shfl_up_sync(kFull, y[n], o);
            if (lane >= o)
            {
                y[n] += z;
            }
        }
    }
#pragma unroll
    for (int32_t n = 0; n < N; ++n)
    {
        tot[n] = __shfl_sync(kFull, y[n], 31);
        pre[n] = __shfl_sync(kFull, y[n] - w[n], warp) + x[n] - v[n];
    }
}

__device__ __forceinline__ uint32_t blockExclusiveSuffix(uint32_t v, uint32_t* ws, uint32_t& total)
{
    int32_t const lane = static_cast<int32_t>(threadIdx.x) & 31;
    int32_t const warp = static_cast<int32_t>(threadIdx.x) >> 5;
    uint32_t x = v;
#pragma unroll
    for (int32_t o = 1; o < 32; o <<= 1)
    {
        uint32_t const y = __shfl_down_sync(kFull, x, o);
        if (lane + o < 32)
        {
            x += y;
        }
    }
    if (lane == 0)
    {
        ws[warp] = x;
    }
    __syncthreads();
    uint32_t const w = ws[lane];
    uint32_t y = w;
#pragma unroll
    for (int32_t o = 1; o < 32; o <<= 1)
    {
        uint32_t const z = __shfl_down_sync(kFull, y, o);
        if (lane + o < 32)
        {
            y += z;
        }
    }
    total = __shfl_sync(kFull, y, 0);
    return __shfl_sync(kFull, y - w, warp) + x - v;
}

__device__ __forceinline__ uint32_t blockExclusiveSuffix(uint32_t v, uint32_t* ws)
{
    uint32_t total = 0;
    return blockExclusiveSuffix(v, ws, total);
}

// Position bases in increasing column order for an 8-vec mask (32 bits -> 8 nibbles).
__device__ __forceinline__ void scanMask8(uint32_t m, uint32_t* ws, uint32_t (&base)[8], uint32_t& total)
{
    uint32_t const v[4] = {nibbleCount(m, 0) | (nibbleCount(m, 1) << 16), nibbleCount(m, 2) | (nibbleCount(m, 3) << 16),
        nibbleCount(m, 4) | (nibbleCount(m, 5) << 16), nibbleCount(m, 6) | (nibbleCount(m, 7) << 16)};
    uint32_t pre[4];
    uint32_t tot[4];
    blockExclusiveScanN<4>(v, ws, pre, tot);
    uint32_t c[8];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
    {
        c[2 * i] = tot[i] & 0xFFFFu;
        c[2 * i + 1] = tot[i] >> 16;
    }
    uint32_t s = 0;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
    {
        base[2 * i] = s + (pre[i] & 0xFFFFu);
        s += c[2 * i];
        base[2 * i + 1] = s + (pre[i] >> 16);
        s += c[2 * i + 1];
    }
    total = s;
}

__device__ __forceinline__ void findLocalCut(
    uint32_t const* h, int32_t nbins, uint32_t need, uint32_t* ws, uint32_t* cut)
{
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    bool const has = 2 * t < nbins;
    uint32_t const c0 = has ? h[2 * t] : 0u;
    uint32_t const c1 = has ? h[2 * t + 1] : 0u;
    uint32_t const above1 = blockExclusiveSuffix(c0 + c1, ws);
    uint32_t const above0 = above1 + c1;
    if (has)
    {
        if (above1 < need && need <= above1 + c1)
        {
            cut[0] = static_cast<uint32_t>(2 * t + 1);
            cut[1] = above1;
            cut[2] = c1;
        }
        else if (above0 < need && need <= above0 + c0)
        {
            cut[0] = static_cast<uint32_t>(2 * t);
            cut[1] = above0;
            cut[2] = c0;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void localSuffix(
    uint32_t const* hist, int32_t nbins, uint32_t* suff, uint32_t* ws, uint32_t* bucketBin)
{
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    bool const has = 2 * t < nbins;
    uint32_t const c0 = has ? hist[2 * t] : 0u;
    uint32_t const c1 = has ? hist[2 * t + 1] : 0u;
    uint32_t total = 0;
    uint32_t const above = blockExclusiveSuffix(c0 + c1, ws, total);
    if (has)
    {
        suff[2 * t + 1] = above + c1;
        suff[2 * t] = above + c1 + c0;
        uint32_t const thr = min(static_cast<uint32_t>(kTopK), total);
        if (bucketBin != nullptr && thr > 0u && above < thr)
        {
            if (above + c1 >= thr)
            {
                *bucketBin = static_cast<uint32_t>(2 * t + 1);
            }
            else if (above + c1 + c0 >= thr)
            {
                *bucketBin = static_cast<uint32_t>(2 * t);
            }
        }
    }
    if (t == 0)
    {
        suff[nbins] = 0;
        if (bucketBin != nullptr && total == 0u)
        {
            *bucketBin = static_cast<uint32_t>(nbins);
        }
    }
    __syncthreads();
}

template <int32_t kCtas>
__device__ __forceinline__ void pushAndSendIss(
    uint32_t const* hist, int32_t nbins, uint32_t* slots, uint32_t bar, uint32_t* red, uint32_t* mc, int32_t c)
{
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    int32_t const perCta = nbins / kCtas;
    int32_t const groupsPerCta = perCta / kGroupBins;
    int32_t const vecs = perCta / 4;
    if (t < kCtas * vecs)
    {
        int32_t const q = t / vecs;
        if (q != c)
        {
            int32_t const k = t - q * vecs;
            pushV4(peerAddr(smemAddr(slots + c * perCta + 4 * k), q),
                *reinterpret_cast<uint4 const*>(hist + q * perCta + 4 * k), peerAddr(bar, q));
        }
    }
    if (t < perCta)
    {
        barWait(bar, 0);
        uint32_t s = hist[c * perCta + t];
#pragma unroll
        for (int32_t q = 0; q < kCtas; ++q)
        {
            if (q != c)
            {
                s += slots[q * perCta + t];
            }
        }
        uint32_t const group = __reduce_add_sync(kFull, s);
        if ((t & 31) == 0)
        {
            red[t >> 5] = group;
        }
        barSyncNamed(2, perCta);
        // Broadcast coarse 32-bin group totals FIRST so peers can locate the winning group early.
        if (t < groupsPerCta / 4)
        {
            multimemSt4(mc + kFineWords + c * groupsPerCta + 4 * t, *reinterpret_cast<uint4 const*>(red + 4 * t));
        }
        // Directly pack 4 adjacent non-saturating 32-bit bins via warp shuffle and multicast from registers.
        uint32_t const s1 = __shfl_down_sync(kFull, s, 1);
        uint32_t const s2 = __shfl_down_sync(kFull, s, 2);
        uint32_t const s3 = __shfl_down_sync(kFull, s, 3);
        if ((t & 3) == 0)
        {
            multimemSt4(mc + c * perCta + t, make_uint4(s, s1, s2, s3));
        }
    }
}

template <int32_t kCtas, bool kIsLocal>
__device__ __forceinline__ void cutOffsets(uint32_t const* misc, uint32_t const* pre, uint32_t preBar0,
    uint32_t const* cut, int32_t level, int32_t mode, uint32_t lowTot, int32_t c, uint32_t* offs)
{
    int32_t const lane = static_cast<int32_t>(threadIdx.x) & 31;
    for (int32_t lv = 0; lv <= level; ++lv)
    {
        barWait(preBar0 + 8u * static_cast<uint32_t>(lv), 0);
    }
    uint32_t aboveQ = 0;
    uint32_t bndQ = 0;
    if (lane < kCtas)
    {
        for (int32_t lv = 0; lv < level; ++lv)
        {
            uint32_t const j = misc[kMiscLevelBin + lv] - misc[kMiscLevelGroup + lv] * kGroupBins;
            aboveQ += pre[(lv * kCtas + lane) * kPreRow + j + 1];
        }
        uint32_t const* const pq = pre + (level * kCtas + lane) * kPreRow;
        uint32_t const j = cut[kCutBin] - cut[kCutGroup] * kGroupBins;
        aboveQ += pq[j + 1];
        bndQ = pq[j] - pq[j + 1];
    }
    uint32_t rankOff = lowTot;
    uint32_t bndRankOff = 0;
    uint32_t takeQ = 0;
    if (mode == kModeTies)
    {
        if constexpr (!kIsLocal)
        {
            rankOff += cut[kCutTiesOff];
        }
        int32_t const takeRank = static_cast<int32_t>(cut[kCutTakeRank]);
        uint32_t xq = bndQ;
#pragma unroll
        for (int32_t o = 1; o < kCtas; o <<= 1)
        {
            uint32_t const y = __shfl_down_sync(kFull, xq, o);
            if (lane + o < kCtas)
            {
                xq += y;
            }
        }
        int32_t const higherQ = static_cast<int32_t>(xq - bndQ);
        takeQ = static_cast<uint32_t>(max(0, min(takeRank - higherQ, static_cast<int32_t>(bndQ))));
    }
    else
    {
        if constexpr (!kIsLocal)
        {
            bndRankOff = cut[kCutBndRankOff];
        }
        if (mode == kModeFull)
        {
            rankOff += bndRankOff;
            takeQ = bndQ;
        }
    }
    uint32_t const outOffC = rankOff + __reduce_add_sync(kFull, lane < c ? aboveQ + takeQ : 0u);
    uint32_t const bndOffC = bndRankOff + __reduce_add_sync(kFull, lane < c ? bndQ : 0u);
    uint32_t const takeC = __shfl_sync(kFull, takeQ, c);
    uint32_t const bndC = __shfl_sync(kFull, bndQ, c);
    uint32_t const aboveC = __shfl_sync(kFull, aboveQ, c);
    if (lane == 0)
    {
        offs[kOffsOut] = outOffC;
        offs[kOffsBnd] = bndOffC;
        offs[kOffsTake] = takeC;
        offs[kOffsBndCta] = bndC;
        offs[kOffsAboveCta] = aboveC;
    }
}

template <int32_t kCtas>
__device__ void receiveCutIss(uint32_t const* ucLevel, uint32_t const* suffLevel, int32_t nbins, int32_t level,
    uint32_t need, uint32_t lowTotPrev, int32_t rank, uint32_t* fine, uint32_t* gsum, uint32_t const* misc,
    uint32_t* pre, uint32_t preBar0, uint32_t* cut, uint32_t* offs, WaitCtx const& wc, int32_t what, int32_t c)
{
    uint32_t* const preL = pre + level * kCtas * kPreRow;
    uint32_t const preBar = preBar0 + 8u * static_cast<uint32_t>(level);
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    int32_t const ngroups = nbins / kGroupBins; // 64 or 32
    int32_t const vecsPerRank = ngroups / 4;    // 16 or 8
    uint32_t* const gAllSum = gsum;
    uint32_t* const gLowSum = gsum + kMaxGroups;
    if (t == 0)
    {
        cut[kCutGroup] = kEmpty;
        cut[kCutBin] = kEmpty;
    }
    // 1. Poll all 4 ranks' coarse group totals (64 v4 loads at L0/L1, 32 at L2).
    if (t < kRanks * vecsPerRank)
    {
        int32_t const r = t / vecsPerRank;
        int32_t const vi = t - r * vecsPerRank;
        uint4 const v = pollVec(ucLevel + int64_t{r} * kHistWords + kFineWords + 4 * vi, 4, wc, what);
        fenceAcquireSys();
        uint32_t const vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int32_t j = 0; j < 4; ++j)
        {
            atomicAdd(&gAllSum[4 * vi + j], vv[j]);
            if (r < rank)
            {
                atomicAdd(&gLowSum[4 * vi + j], vv[j]);
            }
        }
    }
    __syncthreads();
    // 2. Warp 0 finds the crossing group g.
    if (t < 32)
    {
        uint32_t gAll[2];
        uint32_t gLow[2];
#pragma unroll
        for (int32_t k = 0; k < 2; ++k)
        {
            int32_t const g = 2 * t + k;
            gAll[k] = g < ngroups ? gAllSum[g] : 0u;
            gLow[k] = g < ngroups ? gLowSum[g] : 0u;
        }
        uint32_t xa = gAll[0] + gAll[1];
        uint32_t xl = gLow[0] + gLow[1];
#pragma unroll
        for (int32_t o = 1; o < 32; o <<= 1)
        {
            uint32_t const ya = __shfl_down_sync(kFull, xa, o);
            uint32_t const yl = __shfl_down_sync(kFull, xl, o);
            if (t + o < 32)
            {
                xa += ya;
                xl += yl;
            }
        }
        uint32_t const aAbove1 = xa - gAll[0] - gAll[1];
        uint32_t const lAbove1 = xl - gLow[0] - gLow[1];
        int32_t which = -1;
        if (aAbove1 < need && need <= aAbove1 + gAll[1])
        {
            which = 1;
        }
        else if (aAbove1 + gAll[1] < need && need <= aAbove1 + gAll[1] + gAll[0])
        {
            which = 0;
        }
        if (which >= 0)
        {
            cut[kCutGroup] = static_cast<uint32_t>(2 * t + which);
            cut[kCutGroupAbove] = which == 1 ? aAbove1 : aAbove1 + gAll[1];
            cut[kCutGroupAboveLow] = which == 1 ? lAbove1 : lAbove1 + gLow[1];
        }
    }
    __syncthreads();
    int32_t const g = static_cast<int32_t>(cut[kCutGroup]);
    if (g < 0 || g >= ngroups)
    {
        abortKernel(wc, 200 + what);
    }
    uint32_t const needInGroup = need - cut[kCutGroupAbove];
    // Overlap: warps 4..(3 + kCtas - 1) push this CTA's suffix sums for group g to every CTA's preL.
    if (t >= 128 && t < 128 + 32 * (kCtas - 1))
    {
        int32_t const lane = t & 31;
        int32_t const qi = (t >> 5) - 4;
        int32_t const q = qi < c ? qi : qi + 1;
        if (lane < kPreRow / 4)
        {
            uint32_t const* const src = suffLevel + g * kGroupBins + 4 * lane;
            uint4 const val = make_uint4(src[0], src[1], src[2], src[3]);
            uint4* const slot = reinterpret_cast<uint4*>(preL + c * kPreRow) + lane;
            if (qi == 0)
            {
                *slot = val;
            }
            pushV4(peerAddr(smemAddr(slot), q), val, peerAddr(preBar, q));
        }
    }
    // 3. Warp 0 polls all 4 ranks' 32 exact 32-bit fine bins for group g (4 * 8 = 32 v4 loads).
    if (t < kRanks * 8)
    {
        int32_t const r = t >> 3;
        int32_t const vi = t & 7;
        uint4 const v = pollVec(ucLevel + int64_t{r} * kHistWords + g * kGroupBins + 4 * vi, 4, wc, what);
        fenceAcquireSys();
        *reinterpret_cast<uint4*>(fine + r * kGroupBins + 4 * vi) = v;
    }
    // Sync warp 0 (fine polls) and warp 4 (local preL[c] store) before warp 0 reads them.
    if (t < 32 || (t >= 128 && t < 160))
    {
        barSyncNamed(1, 64);
    }
    // 4. Warp 0 finds the cut bin w in group g and computes cut[] + cutOffsets if final cut.
    if (t < 32)
    {
        uint32_t allC = 0;
        uint32_t lowC = 0;
#pragma unroll
        for (int32_t r = 0; r < kRanks; ++r)
        {
            uint32_t const x = fine[r * kGroupBins + t];
            allC += x;
            lowC += r < rank ? x : 0u;
        }
        uint32_t xa = allC;
        uint32_t xl = lowC;
#pragma unroll
        for (int32_t o = 1; o < 32; o <<= 1)
        {
            uint32_t const ya = __shfl_down_sync(kFull, xa, o);
            uint32_t const yl = __shfl_down_sync(kFull, xl, o);
            if (t + o < 32)
            {
                xa += ya;
                xl += yl;
            }
        }
        uint32_t const aAbove = xa - allC;
        uint32_t const lAbove = xl - lowC;
        uint32_t const holder = __ballot_sync(kFull, aAbove < needInGroup && needInGroup <= aAbove + allC);
        if (holder != 0u)
        {
            int32_t const w = lowBit(holder);
            uint32_t const aAboveW = __shfl_sync(kFull, aAbove, w);
            uint32_t const allW = __shfl_sync(kFull, allC, w);
            uint32_t const lAboveW = __shfl_sync(kFull, lAbove, w);
            uint32_t const bc = t < kRanks ? fine[t * kGroupBins + w] : 0u;
            uint32_t const bndRankOff = __reduce_add_sync(kFull, t < rank ? bc : 0u);
            uint32_t const needBin = needInGroup - aAboveW;
            uint32_t xs = bc;
#pragma unroll
            for (int32_t o = 1; o < kRanks; o <<= 1)
            {
                uint32_t const y = __shfl_down_sync(kFull, xs, o);
                if (t + o < kRanks)
                {
                    xs += y;
                }
            }
            int32_t const higher = static_cast<int32_t>(xs - bc);
            int32_t const take = max(0, min(static_cast<int32_t>(needBin) - higher, static_cast<int32_t>(bc)));
            uint32_t const tiesOff = __reduce_add_sync(kFull, t < rank ? static_cast<uint32_t>(take) : 0u);
            uint32_t const takeRank = __shfl_sync(kFull, static_cast<uint32_t>(take), rank);
            uint32_t const aboveAll = cut[kCutGroupAbove] + aAboveW;
            uint32_t const aboveLow = cut[kCutGroupAboveLow] + lAboveW;
            if (t == 0)
            {
                cut[kCutBin] = static_cast<uint32_t>(g * kGroupBins + w);
                cut[kCutAboveAll] = aboveAll;
                cut[kCutBinAll] = allW;
                cut[kCutAboveLow] = aboveLow;
                cut[kCutBndRankOff] = bndRankOff;
                cut[kCutTiesOff] = tiesOff;
                cut[kCutTakeRank] = takeRank;
            }
            __syncwarp();
            uint32_t const needAfter = need - aboveAll;
            int32_t const mode = needAfter == allW
                ? kModeFull
                : (level == kLevels - 1 ? kModeTies
                                        : (allW <= static_cast<uint32_t>(kBoundaryCap) ? kModeCand : kModeNext));
            if (mode != kModeNext)
            {
                cutOffsets<kCtas, false>(misc, pre, preBar0, cut, level, mode, lowTotPrev + aboveLow, c, offs);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void clearPrevious(uint32_t* ucBase, int32_t buf, int32_t row, int32_t recLevels,
    int32_t recOut, int32_t recBnd, WaitCtx const& wc, int32_t ctaIdx, int32_t ctaCnt)
{
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    uint4 const empty = make_uint4(kEmpty, kEmpty, kEmpty, kEmpty);
    uint64_t const policy = createEvictFirstPolicy();
    if (recLevels > 0)
    {
        for (int32_t lv = 0; lv < recLevels; ++lv)
        {
            int32_t const nbins = 1 << levelBits(lv);
            int32_t const fineVecs = nbins / 4;
            int32_t const rankVecs = fineVecs + nbins / (4 * kGroupBins);
            uint32_t* const base = ucBase + histOff(buf, lv, row, 0);
            int32_t const totalV = kRanks * rankVecs;
            for (int32_t i = ctaIdx * kThreads + t; i < totalV; i += ctaCnt * kThreads)
            {
                int32_t const r = i / rankVecs;
                int32_t const j = i - r * rankVecs;
                int32_t const wordOff = j < fineVecs ? 4 * j : kFineWords + 4 * (j - fineVecs);
                uint32_t* const w = base + int64_t{r} * kHistWords + wordOff;
                (void) pollVec(w, 4, wc, 50);
                stEvictFirstV4(w, empty, policy);
            }
        }
    }
    if (recOut > 0)
    {
        int32_t const outVecs = (recOut + 3) / 4;
        uint32_t* const o = ucBase + outOff(buf, row);
        for (int32_t i = ctaIdx * kThreads + t; i < outVecs; i += ctaCnt * kThreads)
        {
            stEvictFirstV4(o + 4 * i, empty, policy);
        }
    }
    if (recBnd > 0)
    {
        int32_t const bndVecs = (2 * recBnd + 3) / 4;
        uint32_t* const b = ucBase + bndOff(buf, row);
        for (int32_t i = ctaIdx * kThreads + t; i < bndVecs; i += ctaCnt * kThreads)
        {
            stEvictFirstV4(b + 4 * i, empty, policy);
        }
    }
    fenceReleaseSys();
}

template <bool kUseMc>
__device__ __forceinline__ void storeWords(uint32_t* dst, uint32_t const* src, int32_t n)
{
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    int32_t const head
        = min(n, static_cast<int32_t>((4u - static_cast<uint32_t>((reinterpret_cast<uintptr_t>(dst) >> 2) & 3u)) & 3u));
    int32_t const vecs = (n - head) / 4;
    int32_t const tail = n - head - 4 * vecs;
    if (t < head)
    {
        if constexpr (kUseMc)
        {
            multimemSt1(dst + t, src[t]);
        }
        else
        {
            stGlobal1(dst + t, src[t]);
        }
    }
    for (int32_t i = t; i < vecs; i += kThreads)
    {
        int32_t const j = head + 4 * i;
        uint4 const val = make_uint4(src[j], src[j + 1], src[j + 2], src[j + 3]);
        if constexpr (kUseMc)
        {
            multimemSt4(dst + j, val);
        }
        else
        {
            stGlobal4(dst + j, val);
        }
    }
    if (t >= 64 && t < 64 + tail)
    {
        int32_t const j = head + 4 * vecs + (t - 64);
        if constexpr (kUseMc)
        {
            multimemSt1(dst + j, src[j]);
        }
        else
        {
            stGlobal1(dst + j, src[j]);
        }
    }
}

__device__ __forceinline__ void storeBucketTokensMc(uint32_t* dst, uint16_t const* idx, uint32_t tokenBase, int32_t n)
{
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    int32_t const head
        = min(n, static_cast<int32_t>((4u - static_cast<uint32_t>((reinterpret_cast<uintptr_t>(dst) >> 2) & 3u)) & 3u));
    int32_t const vecs = (n - head) / 4;
    int32_t const tail = n - head - 4 * vecs;
    if (t < head)
    {
        multimemSt1(dst + t, tokenBase + idx[t]);
    }
    for (int32_t i = t; i < vecs; i += kThreads)
    {
        int32_t const j = head + 4 * i;
        multimemSt4(dst + j,
            make_uint4(tokenBase + idx[j], tokenBase + idx[j + 1], tokenBase + idx[j + 2], tokenBase + idx[j + 3]));
    }
    if (t >= 64 && t < 64 + tail)
    {
        int32_t const j = head + 4 * vecs + (t - 64);
        multimemSt1(dst + j, tokenBase + idx[j]);
    }
}

__device__ __forceinline__ void storeBucketPairsMc(
    uint32_t* dst, uint16_t const* idx, uint32_t const* keys, uint32_t tokenBase, int32_t n)
{
    int32_t const t = (static_cast<int32_t>(threadIdx.x) + kThreads / 2) & (kThreads - 1);
    int32_t const head = min(n, ((reinterpret_cast<uintptr_t>(dst) >> 3) & 1u) != 0u ? 1 : 0);
    int32_t const vecs = (n - head) / 2;
    if (t < head)
    {
        uint32_t const a = idx[0];
        multimemSt2(dst, keys[a], tokenBase + a);
    }
    for (int32_t i = t; i < vecs; i += kThreads)
    {
        int32_t const j = head + 2 * i;
        uint32_t const a = idx[j];
        uint32_t const b = idx[j + 1];
        multimemSt4(dst + 2 * j, make_uint4(keys[a], tokenBase + a, keys[b], tokenBase + b));
    }
    if (t == 64 && head + 2 * vecs < n)
    {
        uint32_t const a = idx[n - 1];
        multimemSt2(dst + 2 * (n - 1), keys[a], tokenBase + a);
    }
}

__device__ void resolveBoundary(uint32_t const (&pk)[4], uint32_t const (&pt)[4], uint32_t pv, uint32_t need,
    int32_t shift, uint32_t keyTop, uint32_t* rh, uint32_t* ws, uint32_t* cut, uint32_t* small, uint32_t* smallCount,
    int32_t* outRow, int32_t base)
{
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    int32_t const w1 = shift > 11 ? 11 : shift;
    int32_t const sh1 = shift - w1;
    uint32_t const mask1 = (1u << w1) - 1u;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
    {
        if ((pv >> i) & 1u)
        {
            atomicAdd(&rh[(pk[i] >> sh1) & mask1], 1u);
        }
    }
    __syncthreads();
    findLocalCut(rh, 1 << w1, need, ws, cut);
    uint32_t const d1 = cut[0];
    uint32_t const need1 = need - cut[1];
    uint32_t const cnt1 = cut[2];
    uint32_t tKey = 0;
    uint32_t tTok = 0;
    if (cnt1 <= static_cast<uint32_t>(kSmallRank))
    {
#pragma unroll
        for (int32_t i = 0; i < 4; ++i)
        {
            if (((pv >> i) & 1u) && ((pk[i] >> sh1) & mask1) == d1)
            {
                uint32_t const slot = atomicAdd(smallCount, 1u);
                small[slot] = pk[i];
                small[kSmallRank + slot] = pt[i];
            }
        }
        __syncthreads();
        if (t < static_cast<int32_t>(cnt1))
        {
            uint32_t const k = small[t];
            uint32_t const tok = small[kSmallRank + t];
            uint32_t higher = 0;
            for (uint32_t j = 0; j < cnt1; ++j)
            {
                uint32_t const kj = small[j];
                uint32_t const tj = small[kSmallRank + j];
                higher += (kj > k || (kj == k && tj > tok)) ? 1u : 0u;
            }
            if (higher == need1 - 1u)
            {
                cut[0] = k;
                cut[1] = tok;
            }
        }
        __syncthreads();
        tKey = cut[0];
        tTok = cut[1];
    }
    else
    {
        uint32_t needR = need1;
        uint32_t prefix = d1;
        uint32_t tie = cnt1;
        if (sh1 > 0)
        {
            __syncthreads();
            for (int32_t i = t; i < (1 << sh1); i += kThreads)
            {
                rh[i] = 0;
            }
            __syncthreads();
            uint32_t const mask2 = (1u << sh1) - 1u;
#pragma unroll
            for (int32_t i = 0; i < 4; ++i)
            {
                if (((pv >> i) & 1u) && ((pk[i] >> sh1) & mask1) == d1)
                {
                    atomicAdd(&rh[pk[i] & mask2], 1u);
                }
            }
            __syncthreads();
            findLocalCut(rh, 1 << sh1, needR, ws, cut);
            prefix = (d1 << sh1) | cut[0];
            needR -= cut[1];
            tie = cut[2];
            __syncthreads();
        }
        uint32_t const kLow = prefix;
        uint32_t const lowMask = (1u << shift) - 1u;
        uint32_t tokPrefix = 0;
        if (needR != tie)
        {
            int32_t rem = 21;
            while (rem > 0)
            {
                int32_t const width = rem > 11 ? 11 : rem;
                int32_t const sh = rem - width;
                uint32_t const matchMask = (1u << (21 - rem)) - 1u;
                for (int32_t i = t; i < (1 << width); i += kThreads)
                {
                    rh[i] = 0;
                }
                __syncthreads();
#pragma unroll
                for (int32_t i = 0; i < 4; ++i)
                {
                    if (((pv >> i) & 1u) && (pk[i] & lowMask) == kLow && ((pt[i] >> rem) & matchMask) == tokPrefix)
                    {
                        atomicAdd(&rh[(pt[i] >> sh) & ((1u << width) - 1u)], 1u);
                    }
                }
                __syncthreads();
                findLocalCut(rh, 1 << width, needR, ws, cut);
                tokPrefix = (tokPrefix << width) | cut[0];
                needR -= cut[1];
                rem = sh;
                __syncthreads();
            }
        }
        tKey = keyTop | kLow;
        tTok = tokPrefix;
    }
    uint32_t win = 0;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
    {
        if (((pv >> i) & 1u) && (pk[i] > tKey || (pk[i] == tKey && pt[i] >= tTok)))
        {
            win |= 1u << i;
        }
    }
    uint32_t const v[1] = {static_cast<uint32_t>(__popc(win & 3u)) | (static_cast<uint32_t>(__popc(win >> 2)) << 16)};
    uint32_t pre[1];
    uint32_t tot[1];
    blockExclusiveScanN<1>(v, ws, pre, tot);
    uint32_t p0 = pre[0] & 0xFFFFu;
    uint32_t p1 = (tot[0] & 0xFFFFu) + (pre[0] >> 16);
#pragma unroll
    for (int32_t i = 0; i < 4; ++i)
    {
        if ((win >> i) & 1u)
        {
            uint32_t& pos = i < 2 ? p0 : p1;
            outRow[base + static_cast<int32_t>(pos)] = static_cast<int32_t>(pt[i]);
            ++pos;
        }
    }
}

template <int32_t kCtas, bool kUseMc>
__device__ void classifyAndEmit(uint32_t* smem, uint32_t validMask, bool hasTail, uint32_t tailMask, int32_t shiftF,
    uint32_t prefix, int32_t mode, int32_t baseTok, int32_t cbase, uint32_t* dstOut, uint32_t* dstBnd)
{
    using L = ClusterLayout<kCtas>;
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    uint4 const* const keys = reinterpret_cast<uint4 const*>(smem + L::kSmemKeys);
    uint32_t* const stage = smem + L::kSmemStage;
    uint32_t* const ws = smem + L::kSmemWs;
    uint32_t* const offs = smem + L::kSmemOffs;

    uint32_t aboveMask = 0;
    uint32_t bndMask = 0;
#pragma unroll
    for (int32_t k = 0; k < L::kVecs; ++k)
    {
        uint32_t const vm = (validMask >> (4 * k)) & 0xFu;
        if (vm != 0u)
        {
            uint4 const kv = keys[t + k * kThreads];
            uint32_t const kk[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                if ((vm >> j) & 1u)
                {
                    uint32_t const s = kk[j] >> shiftF;
                    uint32_t const bit = 1u << (4 * k + j);
                    if (s > prefix)
                    {
                        aboveMask |= bit;
                    }
                    else if (s == prefix)
                    {
                        bndMask |= bit;
                    }
                }
            }
        }
    }
    uint32_t tailAbove = 0;
    uint32_t tailBnd = 0;
    if (hasTail && tailMask != 0u)
    {
        uint4 const kv = keys[t + L::kVecs * kThreads];
        uint32_t const kk[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
        for (int32_t j = 0; j < 4; ++j)
        {
            if ((tailMask >> j) & 1u)
            {
                uint32_t const s = kk[j] >> shiftF;
                uint32_t const bit = 1u << j;
                if (s > prefix)
                {
                    tailAbove |= bit;
                }
                else if (s == prefix)
                {
                    tailBnd |= bit;
                }
            }
        }
    }

    uint32_t selMask = aboveMask;
    uint32_t bndBase[L::kVecs];
    uint32_t selBase[L::kVecs];
    uint32_t bndCountMain = 0;
    uint32_t selCount = 0;
    if (mode != kModeTies)
    {
        if (mode == kModeFull)
        {
            selMask |= bndMask;
        }
        scanMask8(bndMask, ws, bndBase, bndCountMain);
        scanMask8(selMask, ws + 128, selBase, selCount);
    }
    else
    {
        scanMask8(bndMask, ws, bndBase, bndCountMain);
        uint32_t const firstTaken = offs[kOffsBndCta] - offs[kOffsTake];
#pragma unroll
        for (int32_t k = 0; k < L::kVecs; ++k)
        {
            uint32_t pos = bndBase[k];
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                uint32_t const bit = 1u << (4 * k + j);
                if (bndMask & bit)
                {
                    if (pos >= firstTaken)
                    {
                        selMask |= bit;
                    }
                    ++pos;
                }
            }
        }
        scanMask8(selMask, ws + 128, selBase, selCount);
    }

    uint32_t const pairMask = mode == kModeCand ? bndMask : 0u;
    uint32_t const anyMask = selMask | pairMask;
#pragma unroll
    for (int32_t k = 0; k < L::kVecs; ++k)
    {
        if (((anyMask >> (4 * k)) & 0xFu) != 0u)
        {
            int32_t const q = t + k * kThreads;
            uint4 const kv = keys[q];
            uint32_t const kk[4] = {kv.x, kv.y, kv.z, kv.w};
            uint32_t sp = selBase[k];
            uint32_t bp = bndBase[k];
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                uint32_t const bit = 1u << (4 * k + j);
                uint32_t const tok = static_cast<uint32_t>(baseTok + cbase + 4 * q + j);
                if (selMask & bit)
                {
                    stage[sp++] = tok;
                }
                else if (pairMask & bit)
                {
                    if constexpr (kUseMc)
                    {
                        multimemSt2(dstBnd + 2 * int64_t{bp}, kk[j], tok);
                    }
                    else
                    {
                        stRelaxedGpuV2(dstBnd + 2 * int64_t{bp}, kk[j], tok);
                    }
                }
                if (bndMask & bit)
                {
                    ++bp;
                }
            }
        }
    }

    if (hasTail && t < 32)
    {
        int32_t const lane = t;
        uint32_t const tb = static_cast<uint32_t>(__popc(tailBnd));
        uint32_t tbIncl = tb;
#pragma unroll
        for (int32_t o = 1; o < L::kTailVecsPerCta; o <<= 1)
        {
            uint32_t const up = __shfl_up_sync(kFull, tbIncl, o);
            if (lane >= o)
            {
                tbIncl += up;
            }
        }
        uint32_t const tbExcl = tbIncl - tb;
        uint32_t tailSel = tailAbove;
        if (mode == kModeFull)
        {
            tailSel = tailAbove | tailBnd;
        }
        else if (mode == kModeTies)
        {
            uint32_t const firstTakenT = offs[kOffsBndCta] - offs[kOffsTake];
            uint32_t posT = bndCountMain + tbExcl;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                uint32_t const bit = 1u << j;
                if (tailBnd & bit)
                {
                    if (posT >= firstTakenT)
                    {
                        tailSel |= bit;
                    }
                    ++posT;
                }
            }
        }
        uint32_t const ts = static_cast<uint32_t>(__popc(tailSel));
        uint32_t tsIncl = ts;
#pragma unroll
        for (int32_t o = 1; o < L::kTailVecsPerCta; o <<= 1)
        {
            uint32_t const up = __shfl_up_sync(kFull, tsIncl, o);
            if (lane >= o)
            {
                tsIncl += up;
            }
        }
        uint32_t const tsExcl = tsIncl - ts;
        uint32_t const tailSelTot = __shfl_sync(kFull, tsIncl, L::kTailVecsPerCta - 1);
        if (lane == 0)
        {
            offs[kOffsTailSel] = tailSelTot;
        }
        uint32_t const tailPair = mode == kModeCand ? tailBnd : 0u;
        if ((tailSel | tailPair) != 0u)
        {
            int32_t const tailQ = t + L::kVecs * kThreads;
            uint4 const kv = keys[tailQ];
            uint32_t const kk[4] = {kv.x, kv.y, kv.z, kv.w};
            uint32_t sp = selCount + tsExcl;
            uint32_t bp = bndCountMain + tbExcl;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                uint32_t const bit = 1u << j;
                uint32_t const tok = static_cast<uint32_t>(baseTok + cbase + 4 * tailQ + j);
                if (tailSel & bit)
                {
                    stage[sp++] = tok;
                }
                else if (tailPair & bit)
                {
                    if constexpr (kUseMc)
                    {
                        multimemSt2(dstBnd + 2 * int64_t{bp}, kk[j], tok);
                    }
                    else
                    {
                        stRelaxedGpuV2(dstBnd + 2 * int64_t{bp}, kk[j], tok);
                    }
                }
                if (tailBnd & bit)
                {
                    ++bp;
                }
            }
        }
    }
    __syncthreads();
    if (hasTail)
    {
        selCount += offs[kOffsTailSel];
    }
    storeWords<kUseMc>(dstOut, stage, static_cast<int32_t>(selCount));
}

template <int32_t kCtas>
__device__ void classifyAndEmitStreaming(uint32_t* smem, uint32_t const* rowLogits, int32_t chunk, int32_t vCnt,
    int32_t shiftF, uint32_t prefix, int32_t mode, int32_t baseTok, int32_t cbase, uint32_t* dstOut, uint32_t* dstBnd)
{
    using L = ClusterLayout<kCtas>;
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    uint32_t* const stage = smem + L::kSmemStage;
    uint32_t* const ws = smem + L::kSmemWs;
    uint32_t* const offs = smem + L::kSmemOffs;
    uint32_t const firstTaken = mode == kModeTies ? (offs[kOffsBndCta] - offs[kOffsTake]) : 0u;
    uint32_t selRunning = 0;
    uint32_t bndRunning = 0;
    for (int32_t tileBase = 0; 4 * tileBase < chunk; tileBase += kThreads)
    {
        int32_t const q = tileBase + t;
        int32_t const col = cbase + 4 * q;
        uint32_t aboveM = 0;
        uint32_t bndM = 0;
        uint32_t kk[4] = {0u, 0u, 0u, 0u};
        if (4 * q < chunk && col < vCnt)
        {
            uint4 const fv = __ldcg(reinterpret_cast<uint4 const*>(rowLogits + 4 * q));
            kk[0] = orderedKeyBits(fv.x);
            kk[1] = orderedKeyBits(fv.y);
            kk[2] = orderedKeyBits(fv.z);
            kk[3] = orderedKeyBits(fv.w);
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                if (col + j < vCnt)
                {
                    uint32_t const s = kk[j] >> shiftF;
                    if (s > prefix)
                    {
                        aboveM |= 1u << j;
                    }
                    else if (s == prefix)
                    {
                        bndM |= 1u << j;
                    }
                }
            }
        }
        uint32_t const vAb[1] = {static_cast<uint32_t>(__popc(bndM)) | (static_cast<uint32_t>(__popc(aboveM)) << 16)};
        uint32_t preAb[1];
        uint32_t totAb[1];
        blockExclusiveScanN<1>(vAb, ws, preAb, totAb);
        uint32_t const bndOffT = bndRunning + (preAb[0] & 0xFFFFu);
        uint32_t const aboveOffT = preAb[0] >> 16;
        uint32_t const totBndT = totAb[0] & 0xFFFFu;
        uint32_t const totAboveT = totAb[0] >> 16;

        uint32_t selM = aboveM;
        uint32_t selOffT = selRunning + aboveOffT;
        uint32_t totSelT = totAboveT;
        if (mode == kModeFull)
        {
            selM = aboveM | bndM;
            selOffT = selRunning + aboveOffT + (preAb[0] & 0xFFFFu);
            totSelT = totAboveT + totBndT;
        }
        else if (mode == kModeTies)
        {
            uint32_t posT = bndOffT;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                uint32_t const bit = 1u << j;
                if (bndM & bit)
                {
                    if (posT >= firstTaken)
                    {
                        selM |= bit;
                    }
                    ++posT;
                }
            }
            uint32_t const vS[1] = {static_cast<uint32_t>(__popc(selM))};
            uint32_t prefixS[1];
            uint32_t totS[1];
            blockExclusiveScanN<1>(vS, ws + 64, prefixS, totS);
            selOffT = selRunning + prefixS[0];
            totSelT = totS[0];
        }

        uint32_t const pairM = mode == kModeCand ? bndM : 0u;
        if ((selM | pairM) != 0u)
        {
            uint32_t sp = selOffT;
            uint32_t bp = bndOffT;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                uint32_t const bit = 1u << j;
                uint32_t const tok = static_cast<uint32_t>(baseTok + col + j);
                if (selM & bit)
                {
                    stage[sp++] = tok;
                }
                else if (pairM & bit)
                {
                    multimemSt2(dstBnd + 2 * int64_t{bp}, kk[j], tok);
                }
                if (bndM & bit)
                {
                    ++bp;
                }
            }
        }
        selRunning += totSelT;
        bndRunning += totBndT;
        __syncthreads();
    }
    storeWords<true>(dstOut, stage, static_cast<int32_t>(selRunning));
}

template <int32_t kCtas>
__device__ void runLocalBypass(
    uint32_t* smem, uint32_t validMask, int32_t cbase, int32_t* outRow, uint32_t* localBndRow, int32_t c)
{
    using L = ClusterLayout<kCtas>;
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    uint32_t* const hist = smem + L::kSmemHist;
    uint32_t* const suff = smem + L::kSmemSuff;
    uint4 const* const keys = reinterpret_cast<uint4 const*>(smem + L::kSmemKeys);
    uint32_t* const rhist = smem + L::kSmemRHist;
    uint32_t* const slots = smem + L::kSmemSlots;
    uint32_t* const fine = smem + L::kSmemFine;
    uint32_t* const pre = smem + L::kSmemPre;
    uint32_t* const ws = smem + L::kSmemWs;
    uint32_t* const red = smem + L::kSmemRed;
    uint32_t* const cut = smem + L::kSmemCut;
    uint32_t* const offs = smem + L::kSmemOffs;
    uint32_t* const misc = smem + L::kSmemMisc;
    uint32_t* const small = smem + L::kSmemSmall;
    uint32_t const barBase = smemAddr(smem + L::kSmemBar);
    uint32_t const histBar0 = barBase + 8u * kMbarHist;
    uint32_t const preBar0 = barBase + 8u * kMbarPre;
    uint32_t const locCoarseBar0 = barBase + 8u * kMbarLocCoarse;
    uint32_t const locCutBar0 = barBase + 8u * kMbarLocCut;

    uint32_t need = kTopK;
    uint32_t aboveAllTot = 0;
    uint32_t prefix = 0;
    int32_t mode = kModeNext;
    int32_t finalLevel = 0;
    int32_t finalShift = 21;
    uint32_t nbFinal = 0;

    for (int32_t lv = 0; lv < kLevels && mode == kModeNext; ++lv)
    {
        int32_t const shiftNow = levelShift(lv);
        int32_t const bitsNow = levelBits(lv);
        int32_t const nbins = 1 << bitsNow;
        uint32_t const maskNow = (1u << bitsNow) - 1u;
        int32_t const shiftPrev = lv == 0 ? 0 : levelShift(lv - 1);
        int32_t const perCta = nbins / kCtas;
        int32_t const groupsPerCta = perCta / kGroupBins;
        int32_t const ngroups = nbins / kGroupBins;

        if (lv > 0)
        {
#pragma unroll
            for (int32_t k = 0; k < L::kVecs; ++k)
            {
                uint32_t const vm = (validMask >> (4 * k)) & 0xFu;
                if (vm != 0u)
                {
                    uint4 const kv = keys[t + k * kThreads];
                    uint32_t const kk[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j)
                    {
                        if (((vm >> j) & 1u) && (kk[j] >> shiftPrev) == prefix)
                        {
                            atomicAdd(&hist[(kk[j] >> shiftNow) & maskNow], 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();

        uint32_t const hbar = histBar0 + 8u * static_cast<uint32_t>(lv);
        uint32_t const cbar = locCoarseBar0 + 8u * static_cast<uint32_t>(lv);
        uint32_t const kbar = locCutBar0 + 8u * static_cast<uint32_t>(lv);
        uint32_t const pbar = preBar0 + 8u * static_cast<uint32_t>(lv);
        // Local coarse totals reuse smem[kSmemGsum] (128 words) for lv=0/1 and smem[kSmemFine] for lv=2
        // (each level needs at most 64 words; distinct non-overlapping slices avoid cross-level races).
        uint32_t* const coarseLv = (lv < 2) ? (smem + L::kSmemGsum + lv * kMaxGroups) : fine;
        int32_t const vecs = perCta / 4;
        if (t < kCtas * vecs)
        {
            int32_t const q = t / vecs;
            if (q != c)
            {
                int32_t const kv = t - q * vecs;
                pushV4(peerAddr(smemAddr(slots + c * perCta + 4 * kv), q),
                    *reinterpret_cast<uint4 const*>(hist + q * perCta + 4 * kv), peerAddr(hbar, q));
            }
        }
        if (t < perCta)
        {
            barWait(hbar, 0);
            uint32_t s = hist[c * perCta + t];
#pragma unroll
            for (int32_t q = 0; q < kCtas; ++q)
            {
                if (q != c)
                {
                    s += slots[q * perCta + t];
                }
            }
            red[16 + t] = s;
            uint32_t const grp = __reduce_add_sync(kFull, s);
            if ((t & 31) == 0)
            {
                int32_t const gLocal = t >> 5;
                red[gLocal] = grp;
                coarseLv[c * groupsPerCta + gLocal] = grp;
            }
            barSyncNamed(2, perCta);
            int32_t const gVecs = groupsPerCta / 4;
            if (t < (kCtas - 1) * gVecs)
            {
                int32_t const qi = t / gVecs;
                int32_t const gv = t - qi * gVecs;
                int32_t const q = qi < c ? qi : qi + 1;
                uint4 const val = *reinterpret_cast<uint4 const*>(red + 4 * gv);
                pushV4(peerAddr(smemAddr(coarseLv + c * groupsPerCta + 4 * gv), q), val, peerAddr(cbar, q));
            }
        }

        localSuffix(hist, nbins, suff, ws + 192, nullptr);
        if (t < nbins / 4)
        {
            *reinterpret_cast<uint4*>(hist + 4 * t) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (t < 32)
        {
            barWait(cbar, 0);
            int32_t const g0 = 2 * t;
            int32_t const g1 = g0 + 1;
            uint32_t const ga0 = g0 < ngroups ? coarseLv[g0] : 0u;
            uint32_t const ga1 = g1 < ngroups ? coarseLv[g1] : 0u;
            uint32_t xa = ga0 + ga1;
#pragma unroll
            for (int32_t o = 1; o < 32; o <<= 1)
            {
                uint32_t const ya = __shfl_down_sync(kFull, xa, o);
                if (t + o < 32)
                {
                    xa += ya;
                }
            }
            uint32_t const aAbove1 = xa - ga0 - ga1;
            if (aAbove1 < need && need <= aAbove1 + ga1)
            {
                cut[kCutGroup] = static_cast<uint32_t>(g1);
                cut[kCutGroupAbove] = aAbove1;
            }
            else if (aAbove1 + ga1 < need && need <= aAbove1 + ga1 + ga0)
            {
                cut[kCutGroup] = static_cast<uint32_t>(g0);
                cut[kCutGroupAbove] = aAbove1 + ga1;
            }
        }
        __syncthreads();

        int32_t const g = static_cast<int32_t>(cut[kCutGroup]);
        uint32_t const gAbove = cut[kCutGroupAbove];
        uint32_t const needInGroup = need - gAbove;
        int32_t const owner = g / groupsPerCta;
        int32_t const localG = g - owner * groupsPerCta;

        if (t >= 128 && t < 128 + 32 * (kCtas - 1))
        {
            int32_t const lane = t & 31;
            int32_t const qi = (t >> 5) - 4;
            int32_t const q = qi < c ? qi : qi + 1;
            if (lane < kPreRow / 4)
            {
                uint32_t const* const src = suff + g * kGroupBins + 4 * lane;
                uint4 const val = make_uint4(src[0], src[1], src[2], src[3]);
                uint4* const slot = reinterpret_cast<uint4*>(pre + (lv * kCtas + c) * kPreRow) + lane;
                if (qi == 0)
                {
                    *slot = val;
                }
                pushV4(peerAddr(smemAddr(slot), q), val, peerAddr(pbar, q));
            }
        }

        if (c == owner)
        {
            if (t < 32)
            {
                uint32_t const allC = red[16 + localG * kGroupBins + t];
                uint32_t xa = allC;
#pragma unroll
                for (int32_t o = 1; o < 32; o <<= 1)
                {
                    uint32_t const ya = __shfl_down_sync(kFull, xa, o);
                    if (t + o < 32)
                    {
                        xa += ya;
                    }
                }
                uint32_t const aAbove = xa - allC;
                uint32_t const holder = __ballot_sync(kFull, aAbove < needInGroup && needInGroup <= aAbove + allC);
                int32_t const w = lowBit(holder);
                uint32_t const aAboveW = __shfl_sync(kFull, aAbove, w);
                uint32_t const allW = __shfl_sync(kFull, allC, w);
                uint32_t const cutBinU = static_cast<uint32_t>(g * kGroupBins + w);
                uint32_t const aboveAllU = gAbove + aAboveW;
                if (t == 0)
                {
                    cut[kCutBin] = cutBinU;
                    cut[kCutAboveAll] = aboveAllU;
                    cut[kCutBinAll] = allW;
                }
                if (t < kCtas - 1)
                {
                    int32_t const q = t < c ? t : t + 1;
                    pushV4(peerAddr(smemAddr(cut), q), make_uint4(cutBinU, aboveAllU, allW, 0u), peerAddr(kbar, q));
                }
            }
        }
        else if (t == 0)
        {
            barWait(kbar, 0);
        }
        __syncthreads();

        uint32_t const binU = cut[kCutBin];
        uint32_t const aboveAll = cut[kCutAboveAll];
        uint32_t const binAll = cut[kCutBinAll];
        if (t == 0)
        {
            misc[kMiscLevelBin + lv] = binU;
            misc[kMiscLevelGroup + lv] = static_cast<uint32_t>(g);
        }
        aboveAllTot += aboveAll;
        need -= aboveAll;
        prefix = lv == 0 ? binU : ((prefix << bitsNow) | binU);
        if (need == binAll)
        {
            mode = kModeFull;
        }
        else if (lv == kLevels - 1)
        {
            mode = kModeTies;
        }
        else if (binAll <= static_cast<uint32_t>(kBoundaryCap))
        {
            mode = kModeCand;
        }
        else
        {
            mode = kModeNext;
        }
        if (mode != kModeNext)
        {
            finalLevel = lv;
            finalShift = shiftNow;
            nbFinal = binAll;
            if (t == 0)
            {
                cut[kCutTakeRank] = need;
                cut[kCutGroup] = static_cast<uint32_t>(g);
                cut[kCutBin] = binU;
            }
            __syncthreads();
            if (t < 32)
            {
                cutOffsets<kCtas, true>(misc, pre, preBar0, cut, finalLevel, mode, 0u, c, offs);
            }
            __syncthreads();
        }
    }

    uint32_t const totalSel = mode == kModeCand ? aboveAllTot : static_cast<uint32_t>(kTopK);
    uint32_t const outOffC = offs[kOffsOut];
    uint32_t const bndOffC = offs[kOffsBnd];
    classifyAndEmit<kCtas, false>(smem, validMask, false, 0u, finalShift, prefix, mode, 0, cbase,
        reinterpret_cast<uint32_t*>(outRow) + outOffC, localBndRow + 2 * int64_t{bndOffC});
    if (mode == kModeCand)
    {
        // Ensure every thread's global boundary-pair stores are complete before clusterArriveRelease
        // and visible at GPU scope to CTA kCtas - 1 after clusterWait.
        __syncthreads();
        fenceAcqRelGpu();
        __syncwarp();
        clusterArriveRelease();
        clusterWait();
        fenceAcqRelGpu();
        if (c == kCtas - 1)
        {
            int32_t const nb = static_cast<int32_t>(nbFinal);
            int32_t const vecs = (2 * nb + 3) / 4;
            uint4 bv[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
            int32_t bvalid[2] = {0, 0};
#pragma unroll
            for (int32_t k = 0; k < 2; ++k)
            {
                int32_t const vi = t + k * kThreads;
                bvalid[k] = vi < vecs ? min(4, 2 * nb - 4 * vi) : 0;
                if (bvalid[k] > 0)
                {
                    bv[k] = ldRelaxedGpuV4(localBndRow + 4 * vi);
                }
            }
            uint32_t const pk[4] = {bv[0].x, bv[0].z, bv[1].x, bv[1].z};
            uint32_t const pt[4] = {bv[0].y, bv[0].w, bv[1].y, bv[1].w};
            uint32_t const pv = (bvalid[0] >= 2 ? 1u : 0u) | (bvalid[0] == 4 ? 2u : 0u) | (bvalid[1] >= 2 ? 4u : 0u)
                | (bvalid[1] == 4 ? 8u : 0u);
            resolveBoundary(pk, pt, pv, need, finalShift, prefix << finalShift, rhist, ws + 192, cut, small,
                misc + kMiscSmallCount, outRow, static_cast<int32_t>(totalSel));
        }
    }
}

template <int32_t kCtas>
__device__ void runRow(SelectParams const& p, uint32_t* smem, int32_t row, int32_t c, bool isFirst, bool usePdl)
{
    using L = ClusterLayout<kCtas>;
    int32_t const t = static_cast<int32_t>(threadIdx.x);
    uint32_t* const hist = smem + L::kSmemHist;
    uint32_t* const suff = smem + L::kSmemSuff;
    uint4* const keys = reinterpret_cast<uint4*>(smem + L::kSmemKeys);
    uint16_t* const bucket = reinterpret_cast<uint16_t*>(smem + L::kSmemStage);
    uint32_t* const rhist = smem + L::kSmemRHist;
    uint32_t* const slots = smem + L::kSmemSlots;
    uint32_t* const fine = smem + L::kSmemFine;
    uint32_t* const gsum = smem + L::kSmemGsum;
    uint32_t* const pre = smem + L::kSmemPre;
    uint32_t* const ws = smem + L::kSmemWs;
    uint32_t* const red = smem + L::kSmemRed;
    uint32_t* const cut = smem + L::kSmemCut;
    uint32_t* const offs = smem + L::kSmemOffs;
    uint32_t* const misc = smem + L::kSmemMisc;
    uint32_t* const small = smem + L::kSmemSmall;
    uint32_t const barBase = smemAddr(smem + L::kSmemBar);
    uint32_t const histBar0 = barBase + 8u * kMbarHist;
    uint32_t const preBar0 = barBase + 8u * kMbarPre;
    uint32_t const locCoarseBar0 = barBase + 8u * kMbarLocCoarse;
    uint32_t const locCutBar0 = barBase + 8u * kMbarLocCut;

    WaitCtx const wc{p.state, p.timeoutNs, p.rank, row};
    int32_t const seqIdx = row / p.nextN;
    int32_t const sub = row - seqIdx * p.nextN;
    int32_t const kvLen = max(0, p.lengths[seqIdx]);
    if (kvLen > kMaxLength)
    {
        abortKernel(wc, 401);
    }
    int32_t const rowWin = kvLen - p.nextN + sub + 1;
    bool const isIdentity = rowWin <= kTopK;
    bool const useIss = !isIdentity && kvLen > p.bypass && p.multicast != nullptr;
    bool const useLocal = !isIdentity && !useIss;

    if (t == 0)
    {
        misc[kMiscSmallCount] = 0;
        if (!isIdentity)
        {
            for (int32_t lv = 0; lv < kLevels; ++lv)
            {
                int32_t const nbLv = 1 << levelBits(lv);
                int32_t const perLv = nbLv / kCtas;
                int32_t const grpLv = perLv / kGroupBins;
                uint32_t const hb = histBar0 + 8u * static_cast<uint32_t>(lv);
                uint32_t const pb = preBar0 + 8u * static_cast<uint32_t>(lv);
                barInit(hb, 1);
                barInit(pb, 1);
                barArriveExpect(hb, static_cast<uint32_t>((kCtas - 1) * perLv * 4));
                barArriveExpect(pb, static_cast<uint32_t>((kCtas - 1) * kPreRow * 4));
                if (useLocal)
                {
                    uint32_t const cb = locCoarseBar0 + 8u * static_cast<uint32_t>(lv);
                    uint32_t const kb = locCutBar0 + 8u * static_cast<uint32_t>(lv);
                    barInit(cb, 1);
                    barInit(kb, 1);
                    barArriveExpect(cb, static_cast<uint32_t>((kCtas - 1) * grpLv * 4));
                    barArriveExpect(kb, 16u);
                }
            }
            fenceBarInit();
        }
    }
    __syncthreads();
    if (!isIdentity)
    {
        __syncwarp();
        clusterArriveRelaxed();
    }
    if (usePdl && isFirst)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }

    int32_t* const outRow = p.output + int64_t{row} * kTopK;
    if (isIdentity)
    {
        if (t < L::kOutPerCta)
        {
            int32_t const pos = c * L::kOutPerCta + t;
            outRow[pos] = pos < rowWin ? pos : -1;
        }
        return;
    }

    int32_t S = 0;
    int32_t baseTok = 0;
    int32_t vCnt = 0;
    if (useIss)
    {
        int32_t const perRank = (kvLen + kRanks - 1) / kRanks;
        S = ((perRank + kAlignment - 1) / kAlignment) * kAlignment;
        if (S > p.columns || S > kMaxShard)
        {
            abortKernel(wc, 400);
        }
        baseTok = p.rank * S;
        int32_t const nR = max(0, min(kvLen - baseTok, S));
        vCnt = max(0, min(rowWin - baseTok, nR));
    }
    else
    {
        S = ((kvLen + kAlignment - 1) / kAlignment) * kAlignment;
        if (kvLen > p.columns || S > L::kBaseSmemShard)
        {
            abortKernel(wc, 400);
        }
        baseTok = 0;
        vCnt = rowWin;
    }

    int32_t const chunk = S >> L::kLog2Ctas;
    int32_t const cbase = c * chunk;
    // In local bypass mode, kvLen may not be a multiple of kAlignment, so clamp physical loads to p.columns.
    int32_t const loadLim = min(chunk, max(0, p.columns - cbase));
    uint32_t const* const rowLogits = reinterpret_cast<uint32_t const*>(p.logits + int64_t{row} * p.stride + cbase);
    bool const useStreaming = L::kAllowStreaming && useIss && (chunk > L::kKeysPerCta);

    // Issue first 4 raw uint4 loads while clusterWait hides mbarrier-init rendezvous (no FP register NaN exposure).
    uint4 fReg[4];
    if (!useStreaming)
    {
#pragma unroll
        for (int32_t k = 0; k < 4; ++k)
        {
            int32_t const q = t + k * kThreads;
            int32_t const off = 4 * q;
            if (off + 4 <= loadLim)
            {
                fReg[k] = __ldcg(reinterpret_cast<uint4 const*>(rowLogits + off));
            }
            else if (off < loadLim)
            {
                fReg[k] = make_uint4(rowLogits[off], off + 1 < loadLim ? rowLogits[off + 1] : 0u,
                    off + 2 < loadLim ? rowLogits[off + 2] : 0u, 0u);
            }
            else
            {
                fReg[k] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    int32_t buf = 0;
    int32_t prevBuf = 0;
    uint32_t* const rowState = reinterpret_cast<uint32_t*>(p.state + kStateHeaderWords + row * kRowStateWords);
    if (useIss)
    {
        uint64_t const arrivals = ldRelaxedGpuU64(reinterpret_cast<uint64_t const*>(rowState));
        uint64_t const epoch = arrivals >> 3;
        buf = static_cast<int32_t>(epoch % static_cast<uint64_t>(kNumBuffers));
        prevBuf = (buf + kNumBuffers - 1) % kNumBuffers;
        if (t == 0)
        {
            misc[kMiscRec] = ldRelaxedGpuU32(rowState + 2);
            misc[kMiscRec + 1] = ldRelaxedGpuU32(rowState + 3);
            misc[kMiscRec + 2] = ldRelaxedGpuU32(rowState + 4);
        }
    }

    __syncwarp();
    clusterWait();

    // Stage ordered keys in SMEM, build validMask, and fuse lv==0 histogram from registers.
    uint32_t validMask = 0;
    bool hasTail = false;
    uint32_t tailMask = 0;
    if (!useStreaming)
    {
#pragma unroll
        for (int32_t k = 0; k < 4; ++k)
        {
            int32_t const q = t + k * kThreads;
            if (4 * q < chunk)
            {
                uint32_t const k0 = orderedKeyBits(fReg[k].x);
                uint32_t const k1 = orderedKeyBits(fReg[k].y);
                uint32_t const k2 = orderedKeyBits(fReg[k].z);
                uint32_t const k3 = orderedKeyBits(fReg[k].w);
                keys[q] = make_uint4(k0, k1, k2, k3);
                int32_t const col = cbase + 4 * q;
                if (col + 3 < vCnt)
                {
                    validMask |= 0xFu << (4 * k);
                    atomicAdd(&hist[k0 >> 21], 1u);
                    atomicAdd(&hist[k1 >> 21], 1u);
                    atomicAdd(&hist[k2 >> 21], 1u);
                    atomicAdd(&hist[k3 >> 21], 1u);
                }
                else
                {
                    uint32_t const kk[4] = {k0, k1, k2, k3};
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j)
                    {
                        if (col + j < vCnt)
                        {
                            validMask |= 1u << (4 * k + j);
                            atomicAdd(&hist[kk[j] >> 21], 1u);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int32_t k = 4; k < L::kVecs; ++k)
        {
            int32_t const q = t + k * kThreads;
            int32_t const off = 4 * q;
            if (off < chunk)
            {
                uint4 fv = make_uint4(0u, 0u, 0u, 0u);
                if (off + 4 <= loadLim)
                {
                    fv = __ldcg(reinterpret_cast<uint4 const*>(rowLogits + off));
                }
                else if (off < loadLim)
                {
                    fv = make_uint4(rowLogits[off], off + 1 < loadLim ? rowLogits[off + 1] : 0u,
                        off + 2 < loadLim ? rowLogits[off + 2] : 0u, 0u);
                }
                uint32_t const k0 = orderedKeyBits(fv.x);
                uint32_t const k1 = orderedKeyBits(fv.y);
                uint32_t const k2 = orderedKeyBits(fv.z);
                uint32_t const k3 = orderedKeyBits(fv.w);
                keys[q] = make_uint4(k0, k1, k2, k3);
                int32_t const col = cbase + off;
                if (col + 3 < vCnt)
                {
                    validMask |= 0xFu << (4 * k);
                    atomicAdd(&hist[k0 >> 21], 1u);
                    atomicAdd(&hist[k1 >> 21], 1u);
                    atomicAdd(&hist[k2 >> 21], 1u);
                    atomicAdd(&hist[k3 >> 21], 1u);
                }
                else
                {
                    uint32_t const kk[4] = {k0, k1, k2, k3};
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j)
                    {
                        if (col + j < vCnt)
                        {
                            validMask |= 1u << (4 * k + j);
                            atomicAdd(&hist[kk[j] >> 21], 1u);
                        }
                    }
                }
            }
        }
        hasTail = chunk > L::kBaseKeysPerCta;
        if (hasTail && t < L::kTailVecsPerCta)
        {
            int32_t const tailQ = t + L::kVecs * kThreads;
            int32_t const off = 4 * tailQ;
            // Check that the tail vector (if any) stays in bounds of p.columns; in ISS mode S <= p.columns.
            if (off + 4 <= loadLim)
            {
                uint4 const fv = __ldcg(reinterpret_cast<uint4 const*>(rowLogits + off));
                uint32_t const kk[4]
                    = {orderedKeyBits(fv.x), orderedKeyBits(fv.y), orderedKeyBits(fv.z), orderedKeyBits(fv.w)};
                keys[tailQ] = make_uint4(kk[0], kk[1], kk[2], kk[3]);
                int32_t const col = cbase + off;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j)
                {
                    if (col + j < vCnt)
                    {
                        tailMask |= 1u << j;
                        atomicAdd(&hist[kk[j] >> 21], 1u);
                    }
                }
            }
            else if (off < loadLim)
            {
                uint4 const fv = make_uint4(rowLogits[off], off + 1 < loadLim ? rowLogits[off + 1] : 0u,
                    off + 2 < loadLim ? rowLogits[off + 2] : 0u, 0u);
                uint32_t const kk[4]
                    = {orderedKeyBits(fv.x), orderedKeyBits(fv.y), orderedKeyBits(fv.z), orderedKeyBits(fv.w)};
                keys[tailQ] = make_uint4(kk[0], kk[1], kk[2], kk[3]);
                int32_t const col = cbase + off;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j)
                {
                    if (col + j < vCnt)
                    {
                        tailMask |= 1u << j;
                        atomicAdd(&hist[kk[j] >> 21], 1u);
                    }
                }
            }
        }
    }

    if (useLocal)
    {
        runLocalBypass<kCtas>(smem, validMask, cbase, outRow, p.localBnd + int64_t{row} * kBoundaryCap * 2, c);
        return;
    }

    // ISS Histogram-Exchange path.
    uint32_t need = kTopK;
    uint32_t aboveAllTot = 0;
    uint32_t lowTot = 0;
    uint32_t prefix = 0;
    int32_t mode = kModeNext;
    int32_t finalLevel = 0;
    int32_t finalShift = 21;
    uint32_t nbFinal = 0;

    for (int32_t lv = 0; lv < kLevels && mode == kModeNext; ++lv)
    {
        int32_t const shiftNow = levelShift(lv);
        int32_t const bitsNow = levelBits(lv);
        int32_t const nbins = 1 << bitsNow;
        uint32_t const maskNow = (1u << bitsNow) - 1u;
        int32_t const shiftPrev = lv == 0 ? 0 : levelShift(lv - 1);

        if (useStreaming)
        {
            for (int32_t q = t; 4 * q < chunk; q += kThreads)
            {
                int32_t const col = cbase + 4 * q;
                if (col < vCnt)
                {
                    uint4 const fv = __ldcg(reinterpret_cast<uint4 const*>(rowLogits + 4 * q));
                    uint32_t const kk[4]
                        = {orderedKeyBits(fv.x), orderedKeyBits(fv.y), orderedKeyBits(fv.z), orderedKeyBits(fv.w)};
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j)
                    {
                        if (col + j < vCnt && (lv == 0 || (kk[j] >> shiftPrev) == prefix))
                        {
                            atomicAdd(&hist[(kk[j] >> shiftNow) & maskNow], 1u);
                        }
                    }
                }
            }
        }
        else if (lv > 0)
        {
#pragma unroll
            for (int32_t k = 0; k < L::kVecs; ++k)
            {
                uint32_t const vm = (validMask >> (4 * k)) & 0xFu;
                if (vm != 0u)
                {
                    uint4 const kv = keys[t + k * kThreads];
                    uint32_t const kk[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j)
                    {
                        if (((vm >> j) & 1u) && (kk[j] >> shiftPrev) == prefix)
                        {
                            atomicAdd(&hist[(kk[j] >> shiftNow) & maskNow], 1u);
                        }
                    }
                }
            }
            if (hasTail && tailMask != 0u)
            {
                uint4 const kv = keys[t + L::kVecs * kThreads];
                uint32_t const kk[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                for (int32_t j = 0; j < 4; ++j)
                {
                    if (((tailMask >> j) & 1u) && (kk[j] >> shiftPrev) == prefix)
                    {
                        atomicAdd(&hist[(kk[j] >> shiftNow) & maskNow], 1u);
                    }
                }
            }
        }
        __syncthreads();

        uint32_t* const mcLv = p.multicast + histOff(buf, lv, row, p.rank);
        uint32_t const* const ucLv = p.local + histOff(buf, lv, row, 0);
        pushAndSendIss<kCtas>(hist, nbins, slots, histBar0 + 8u * static_cast<uint32_t>(lv), red, mcLv, c);

        // Hide gsum zero, localSuffix, hist zero, and L0 bucketing behind NVLink flight #1.
        if (t < 2 * kMaxGroups)
        {
            gsum[t] = 0;
        }
        localSuffix(hist, nbins, suff, ws + 192, lv == 0 ? misc + kMiscBucketBin : nullptr);
        if (t < nbins / 4)
        {
            *reinterpret_cast<uint4*>(hist + 4 * t) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (lv == 0)
        {
            // Keep L0 bucketing bounded to chunk <= 16,384 (kStageCap / 2) and suff[bucketBin] <= kStageCap.
            uint32_t bucketBin = (useStreaming || chunk > 16384) ? static_cast<uint32_t>(kBins) : misc[kMiscBucketBin];
            if (bucketBin < static_cast<uint32_t>(kBins) && suff[bucketBin] > kStageCap)
            {
                bucketBin = static_cast<uint32_t>(kBins);
            }
            if (t == 0)
            {
                misc[kMiscBucketBin] = bucketBin;
            }
            __syncthreads();
            if (bucketBin < static_cast<uint32_t>(kBins))
            {
#pragma unroll
                for (int32_t k = 0; k < L::kVecs; ++k)
                {
                    uint32_t const vm = (validMask >> (4 * k)) & 0xFu;
                    if (vm != 0u)
                    {
                        int32_t const q = t + k * kThreads;
                        uint4 const kv = keys[q];
                        uint32_t const kk[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                        for (int32_t j = 0; j < 4; ++j)
                        {
                            uint32_t const b = kk[j] >> 21;
                            if (((vm >> j) & 1u) && b >= bucketBin)
                            {
                                uint32_t const pos = suff[b + 1] + atomicAdd(&rhist[b], 1u);
                                bucket[pos] = static_cast<uint16_t>(4 * q + j);
                            }
                        }
                    }
                }
                if (hasTail && tailMask != 0u)
                {
                    int32_t const tailQ = t + L::kVecs * kThreads;
                    uint4 const kv = keys[tailQ];
                    uint32_t const kk[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j)
                    {
                        uint32_t const b = kk[j] >> 21;
                        if (((tailMask >> j) & 1u) && b >= bucketBin)
                        {
                            uint32_t const pos = suff[b + 1] + atomicAdd(&rhist[b], 1u);
                            bucket[pos] = static_cast<uint16_t>(4 * tailQ + j);
                        }
                    }
                }
            }
        }

        receiveCutIss<kCtas>(
            ucLv, suff, nbins, lv, need, lowTot, p.rank, fine, gsum, misc, pre, preBar0, cut, offs, wc, 1 + lv, c);
        uint32_t const binU = cut[kCutBin];
        if (binU == kEmpty)
        {
            abortKernel(wc, 300 + lv);
        }
        uint32_t const aboveAll = cut[kCutAboveAll];
        uint32_t const binAll = cut[kCutBinAll];
        uint32_t const aboveLow = cut[kCutAboveLow];
        if (t == 0)
        {
            misc[kMiscLevelBin + lv] = binU;
            misc[kMiscLevelGroup + lv] = cut[kCutGroup];
        }
        aboveAllTot += aboveAll;
        lowTot += aboveLow;
        need -= aboveAll;
        prefix = lv == 0 ? binU : ((prefix << bitsNow) | binU);
        if (need == binAll)
        {
            mode = kModeFull;
        }
        else if (lv == kLevels - 1)
        {
            mode = kModeTies;
        }
        else if (binAll <= static_cast<uint32_t>(kBoundaryCap))
        {
            mode = kModeCand;
        }
        else
        {
            mode = kModeNext;
        }
        if (mode != kModeNext)
        {
            finalLevel = lv;
            finalShift = shiftNow;
            nbFinal = binAll;
        }
    }

    int32_t const levelsUsed = finalLevel + 1;
    uint32_t const totalSel = mode == kModeCand ? aboveAllTot : static_cast<uint32_t>(kTopK);
    uint32_t const outOffC = offs[kOffsOut];
    uint32_t const bndOffC = offs[kOffsBnd];
    uint32_t* const mcOut = p.multicast + outOff(buf, row) + outOffC;
    uint32_t* const mcBnd = p.multicast + bndOff(buf, row) + 2 * int64_t{bndOffC};

    // Multicast selected tokens + boundary pairs (NVLink flight #2).
    if (useStreaming)
    {
        classifyAndEmitStreaming<kCtas>(
            smem, rowLogits, chunk, vCnt, finalShift, prefix, mode, baseTok, cbase, mcOut, mcBnd);
    }
    else if (finalLevel == 0 && misc[kMiscBucketBin] < static_cast<uint32_t>(kBins))
    {
        uint32_t const nAbove = offs[kOffsAboveCta];
        uint32_t const bndCnt = offs[kOffsBndCta];
        uint32_t const selCnt = mode == kModeFull ? nAbove + bndCnt : nAbove;
        uint32_t const tokBase = static_cast<uint32_t>(baseTok + cbase);
        storeBucketTokensMc(mcOut, bucket, tokBase, static_cast<int32_t>(selCnt));
        if (mode == kModeCand)
        {
            storeBucketPairsMc(
                mcBnd, bucket + nAbove, reinterpret_cast<uint32_t const*>(keys), tokBase, static_cast<int32_t>(bndCnt));
        }
    }
    else
    {
        classifyAndEmit<kCtas, true>(
            smem, validMask, hasTail, tailMask, finalShift, prefix, mode, baseTok, cbase, mcOut, mcBnd);
    }

    // Advance per-row arrival count off the critical path while flight #2 travels.
    if (t == 0)
    {
        atomAddRelaxedGpuU64(reinterpret_cast<uint64_t*>(rowState), L::kArrivalStep);
    }

    // Hide clearPrevious and resolver prefetch behind flight #2.
    int32_t const nb = static_cast<int32_t>(nbFinal);
    bool const resolver = (mode == kModeCand) && (c == kCtas - 1);
    uint32_t const* const ucBnd = p.local + bndOff(buf, row);
    uint32_t const* const ucOut = p.local + outOff(buf, row);
    uint4 bv[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    int32_t bvalid[2] = {0, 0};
    if (resolver)
    {
        int32_t const vecs = (2 * nb + 3) / 4;
#pragma unroll
        for (int32_t k = 0; k < 2; ++k)
        {
            int32_t const vi = t + k * kThreads;
            bvalid[k] = vi < vecs ? min(4, 2 * nb - 4 * vi) : 0;
            if (bvalid[k] > 0)
            {
                bv[k] = ldRelaxedSysV4(ucBnd + 4 * vi);
            }
        }
        for (int32_t i = static_cast<int32_t>(misc[kMiscBucketBin]) + t; i < kBins; i += kThreads)
        {
            rhist[i] = 0;
        }
        __syncthreads();
    }
    else
    {
        clearPrevious(p.local, prevBuf, row, static_cast<int32_t>(misc[kMiscRec]),
            static_cast<int32_t>(misc[kMiscRec + 1]), static_cast<int32_t>(misc[kMiscRec + 2]), wc, c,
            mode == kModeCand ? kCtas - 1 : kCtas);
    }

    // Copy output stage into outRow (each CTA owns kOutPerCta words).
    if (t < L::kOutPerCta / 4)
    {
        int32_t const pos = c * L::kOutPerCta + 4 * t;
        int32_t const valid = min(4, max(0, static_cast<int32_t>(totalSel) - pos));
        if (valid > 0)
        {
            uint4 const w = pollVec(ucOut + pos, valid, wc, 10);
            fenceAcquireSys();
            if (valid == 4)
            {
                stGlobal4(reinterpret_cast<uint32_t*>(outRow + pos), w);
            }
            else
            {
                uint32_t const ww[4] = {w.x, w.y, w.z, w.w};
                for (int32_t j = 0; j < valid; ++j)
                {
                    stGlobal1(reinterpret_cast<uint32_t*>(outRow + pos + j), ww[j]);
                }
            }
        }
    }

    if (resolver)
    {
        PollClock clk;
        while (anyEmpty(bv[0], bvalid[0]) || anyEmpty(bv[1], bvalid[1]))
        {
            clk.tick(wc, 11);
#pragma unroll
            for (int32_t k = 0; k < 2; ++k)
            {
                if (anyEmpty(bv[k], bvalid[k]))
                {
                    bv[k] = ldRelaxedSysV4(ucBnd + 4 * (t + k * kThreads));
                }
            }
        }
        fenceAcquireSys();
        uint32_t const pk[4] = {bv[0].x, bv[0].z, bv[1].x, bv[1].z};
        uint32_t const pt[4] = {bv[0].y, bv[0].w, bv[1].y, bv[1].w};
        uint32_t const pv = (bvalid[0] >= 2 ? 1u : 0u) | (bvalid[0] == 4 ? 2u : 0u) | (bvalid[1] >= 2 ? 4u : 0u)
            | (bvalid[1] == 4 ? 8u : 0u);
        resolveBoundary(pk, pt, pv, need, finalShift, prefix << finalShift, rhist, ws + 192, cut, small,
            misc + kMiscSmallCount, outRow, static_cast<int32_t>(totalSel));
    }

    // Record what this launch wrote for the next exchange launch's clearPrevious.
    if (t == 0 && c == 0)
    {
        stRelaxedGpuU32(rowState + 2, static_cast<uint32_t>(levelsUsed));
        stRelaxedGpuU32(rowState + 3, totalSel);
        stRelaxedGpuU32(rowState + 4, mode == kModeCand ? static_cast<uint32_t>(nb) : 0u);
    }
}

template <int32_t kCtas>
__global__ void __launch_bounds__(kThreads, 1) selectClusterKernel(SelectParams p, bool usePdl)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    using L = ClusterLayout<kCtas>;
    extern __shared__ __align__(128) uint32_t smem[];
    int32_t const bid = static_cast<int32_t>(blockIdx.x);
    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const gridX = static_cast<int32_t>(gridDim.x);
    int32_t const c = bid & (kCtas - 1);
    int32_t const cid = bid >> L::kLog2Ctas;
    int32_t const numClusters = gridX >> L::kLog2Ctas;
    uint32_t* const hist = smem + L::kSmemHist;
    uint32_t* const rhist = smem + L::kSmemRHist;

    // Overlap initial SMEM zeroing with predecessor MQA tail (PDL).
    uint4 const zero = make_uint4(0u, 0u, 0u, 0u);
    if (tid < kBins / 4)
    {
        *reinterpret_cast<uint4*>(hist + 4 * tid) = zero;
    }
    else
    {
        *reinterpret_cast<uint4*>(rhist + 4 * (tid - kBins / 4)) = zero;
    }

    for (int32_t row = cid; row < p.rows; row += numClusters)
    {
        bool const isFirst = (row == cid);
        int32_t const nextRow = row + numClusters;
        bool const isLast = (nextRow >= p.rows);
        if (!isFirst)
        {
            if (tid < kBins / 4)
            {
                *reinterpret_cast<uint4*>(hist + 4 * tid) = zero;
            }
            else
            {
                *reinterpret_cast<uint4*>(rhist + 4 * (tid - kBins / 4)) = zero;
            }
        }
        runRow<kCtas>(p, smem, row, c, isFirst, usePdl);
        if (!isLast)
        {
            __syncthreads();
            __syncwarp();
            clusterArriveRelease();
            clusterWait();
        }
    }
#else
    (void) p;
    (void) usePdl;
#endif
}

void check(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template <int32_t kCtas>
void ensureConfigured(int device)
{
    static thread_local bool configured[64] = {};
    if (device < 0 || device >= 64 || !configured[device])
    {
        check(cudaFuncSetAttribute(selectClusterKernel<kCtas>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(ClusterLayout<kCtas>::kSmemBytes)));
        if (device >= 0 && device < 64)
        {
            configured[device] = true;
        }
    }
}

template <int32_t kCtas>
int maxClustersForDevice(int device)
{
    static thread_local int cached[64] = {};
    if (device >= 0 && device < 64 && cached[device] > 0)
    {
        return cached[device];
    }
    ensureConfigured<kCtas>(device);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kCtas, 1, 1);
    cfg.blockDim = dim3(kThreads, 1, 1);
    cfg.dynamicSmemBytes = ClusterLayout<kCtas>::kSmemBytes;
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = kCtas;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int maxClusters = 0;
    check(cudaOccupancyMaxActiveClusters(&maxClusters, selectClusterKernel<kCtas>, &cfg));
    if (device >= 0 && device < 64 && maxClusters > 0)
    {
        cached[device] = maxClusters;
    }
    return maxClusters;
}

template <int32_t kCtas>
void launchCluster(SelectParams const& params, cudaStream_t stream)
{
    int device = 0;
    check(cudaGetDevice(&device));
    int const maxClusters = maxClustersForDevice<kCtas>(device);
    if (maxClusters <= 0)
    {
        throw std::runtime_error("ml4_tp4_iss: device cannot host a cluster of size " + std::to_string(kCtas));
    }
    int const numClusters = params.rows < maxClusters ? params.rows : maxClusters;
    bool const usePdl = tensorrt_llm::common::getEnvEnablePDL();
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(numClusters * kCtas, 1, 1);
    config.blockDim = dim3(kThreads, 1, 1);
    config.dynamicSmemBytes = ClusterLayout<kCtas>::kSmemBytes;
    config.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = kCtas;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = usePdl ? 1 : 0;
    config.attrs = attrs;
    config.numAttrs = 2;
    check(cudaLaunchKernelEx(&config, selectClusterKernel<kCtas>, params, usePdl));
    check(cudaGetLastError());
}

} // namespace

int residentRows()
{
    int dev = 0;
    check(cudaGetDevice(&dev));
    int multicast = 0;
    int maxSmemOptin = 0;
    check(cudaDeviceGetAttribute(&maxSmemOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    if (cuDeviceGetAttribute(&multicast, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev) != CUDA_SUCCESS || !multicast)
    {
        return 0;
    }
    if (static_cast<size_t>(maxSmemOptin) < ClusterLayout<8>::kSmemBytes
        || static_cast<size_t>(maxSmemOptin) < ClusterLayout<4>::kSmemBytes)
    {
        return 0;
    }
    int const c8 = maxClustersForDevice<8>(dev);
    int const c4 = maxClustersForDevice<4>(dev);
    // Persistent single-wave clusters require at least 8 concurrent 8-CTA clusters (for rows <= 8)
    // and at least 1 concurrent 4-CTA cluster (all ranks execute identical cluster loop schedule).
    if (c8 < (kCompactClusterMinRows - 1) || c4 < 1)
    {
        return 0;
    }
    return kRows;
}

void prepare(ShardParams const& p, int batch, cudaStream_t stream)
{
    prepareKernel<<<batch, 256, 0, stream>>>(p);
    check(cudaGetLastError());
}

void select(SelectParams const& inParams, cudaStream_t stream)
{
    SelectParams params = inParams;
    if (params.timeoutNs == 0)
    {
        params.timeoutNs = kDefaultTimeoutNs;
    }
    if (params.rows >= kCompactClusterMinRows)
    {
        launchCluster<4>(params, stream);
    }
    else
    {
        launchCluster<8>(params, stream);
    }
}

} // namespace kernels::mistral_large4::tp4

TRTLLM_MV2_NAMESPACE_END
