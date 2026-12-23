/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// rsx_b1.cu: the target-probability row parameters of the stock
// fused_compute_probs_from_logits (thop -> invokeFusedSampling, probs only) without writing the dense rows.
// Built WITHOUT fast math (the shipped fusedSampling library's flags), including the in-tree fusedSampling headers
// (ops/spec/_head_sampler), so weightOf / combineOnlineSoftmax / loadRowParams are the shipped functions.
//
// The stock call picks a family from its row count R (shouldUseMultiCta): R <= 32 -> split (8 contiguous vocab slices x
// 512 threads, scalar strided, partials merged in slice order; finalize 1024-thread CTA), else one CTA per row of BLOCK
// = 1024 (R <= 128) / 512 threads. Per row it produces maxScaled, totalMass, the top-p threshold (radix descent over
// float atomics) and keptMass; p_i = w_i >= thr ? w_i * (1 / keptMass) : 0 with w_i = __expf(__fmul_rn(l_i, 1/T) - max).
// Here:
//   stats  : the family's exact per-thread folds and block reductions (virtual threads, many CTAs per row) -> exact.
//   thresh : the same 8-bit x 4 radix descent and decision rule; bucket masses summed in another order.
//   kept   : the family's exact per-thread kept-mass sums (BLOCK / 1024 virtual threads) and block reduce -> exact.
// Supported rows: any of top-k / min-p / top-p, or no filter. Top-k / min-p rows (row_params_f with filtered, strict only)
// run the stock body's passes 2 / 3a / 3b (min-p re-total, findThreshold by count, then by mass) with the shipped functions
// on the stock CTA shape (strictFilterKernel: split -> the 1024-thread finalize body, single -> BLOCK), so the threshold is
// the stock one (top-k / min-p: bit for bit, the descent counts integers; top-p after them: the stock's own bucket-mass
// accumulation, as for top-p alone); keptMass then follows the body's rule (state 3: kept sum iff threshold > 0) on the
// family's exact kept fold. With fast_top_k, rows with top-k alone (no min-p, top-p 1) instead take the same count descent
// spread over many CTAs per row (topkHistKernel / topkDescendKernel: integer counts, so the same threshold bits), whose
// gathered kept weights also give the kept fold's per-thread partials. Each row takes its own path within one call.
// Unfiltered calls (row_params, or row_params_f with filtered false) launch today's kernels.
// BF16 source: row_params_bf reads the UNCAPPED BF16 gathered logits ([shards][Rg][vloc] bit patterns) through an
// exact LUT of the stock soft cap (lut[bits] = soft_capped_logits(bf16(bits)) computed by the stock Triton kernel on all 65536
// patterns), padding rows (slot == dummy) read +0.0 exactly as the stock zero-fill of the capped rows; the stats / kept folds read
// through that accessor, so every value equals the materialized row's. Top-p rows' descents read an fp32 scratch row materialized
// from the same accessor (top_p 1 rows never touch it). Kept-fold skip: the kept sum is computed only for rows whose
// keptMass the stock rule uses (split: state != no-filter; single: threshold > 0).
#include "fusedSamplingKernelsCommon.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>

namespace fs = tensorrt_llm::kernels::fusedSampling;

// ---- PDL (launch overlap only, no arithmetic change). Every kernel of this file first waits for the previous
// grid in the stream (griddepcontrol.wait: its completion and memory) and then lets the next grid launch (launch_dependents), so
// consecutive launches overlap their latency; most of the row-parameter launches are empty at top_p 1.
__device__ __forceinline__ void pdlEnter()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

static constexpr bool kRsxPdl = true;

template <typename... KArgs, typename... Args>
void rsxLaunch(void (*kernel)(KArgs...), dim3 grid, dim3 block, cudaStream_t stream, Args... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = kRsxPdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
}

namespace
{

constexpr int kRowP = 8; // tempInv, maxScaled, threshold, scale, keptMass, totalMass, argmax bits, flags
constexpr int kFoldThreads = 128;
constexpr int kCandMax = 65536;
constexpr int kHistBlock = 256;
//! A bucket lower edge: weights at or above it are gathered speculatively during pass 0.
__device__ __constant__ float kSpecFloor = 0.0001220703125f;  // 2^-13 = bits 0x39 << 24: the LOWER edge of bucket 0x39
// (8-bit digit = sign + top 7 exponent bits, so a bucket spans 2 exponents; every weight of a bucket >= 0x39 is >= 2^-13)

struct B1Args
{
    float const* logits; // [R, V] fp32 (the materialized capped row the stock call reads; BF16 src: top-p rows' scratch)
    uint16_t const* bf;  // BF16 source: BF16 bit patterns [shards][Rg][vloc] (nullptr: fp32 logits)
    float const* lut;    // BF16 source: [65536] the stock capped fp32 value of each BF16 pattern
    float const* fr;     // raw32: the stock-capped FP32 values in the raw gather layout [shards][Rg][vloc] (nullptr: none)
    int shards;
    int Rg;
    int vloc;
    int vlocv;
    uint32_t magicV;     // ceil(2^32 / vlocv), ceil(2^32 / vloc): shard index by one __umulhi + a correction
    uint32_t magicE;
    int64_t const* padSlots; // BF16 src: [rows / rpr] slot ids; row r is padding when padSlots[r / rpr] == dummy (nullptr: none)
    int64_t dummy;
    int rpr;
    float const* temps;
    float const* topPs;
    int32_t const* topKs; // row_params_f (filtered): per-row top_k (nullptr: no top-k / min-p row in the call)
    float const* minPs;   // row_params_f (filtered): per-row min_p (nullptr with topKs)
    int fastTopK;         // 1: top-k-only rows take the grid radix descent (topkHistKernel / topkDescendKernel)
    uint32_t* kdesc;      // [R, 8] grid descent state (see topkHistKernel); nullptr unless fastTopK
    int* kcount;          // [R, 256] grid descent's first-digit histogram
    int* cidx;            // [R, kCandMax] vocabulary ids of the gathered weights in cand
    int R;
    int V;
    int vt;        // virtual threads of the stats / kept folds (family)
    int split;     // 1: split family
    float* rowp;   // [R, kRowP]
    fs::OnlineSoftmax* states; // [R, max(vt, 8)]
    float* partial;            // [R, vt] kept partials
    int* hcount;               // [R, 256]
    float* hmass;              // [R, 256]
    uint32_t* desc;            // [R, 8]: prefix, mask, pass0fired, chosen bucket count, candCount, overflow, done, -
    float* descf;              // [R, 4]: massHi, targetMass, -
    float* cand;               // [R, kCandMax]
};

__device__ __forceinline__ float const* rowOf(B1Args const& a, int r)
{
    return a.logits + static_cast<size_t>(r) * a.V;
}

__device__ __forceinline__ bool padRow(B1Args const& a, int r)
{
    return a.padSlots != nullptr && a.padSlots[r / a.rpr] == a.dummy;
}

//! floor(n / d) with magic = ceil(2^32 / d): __umulhi gives floor(n / d) or one more; one compare corrects it.
__device__ __forceinline__ uint32_t shardOf(uint32_t n, uint32_t d, uint32_t magic)
{
    uint32_t q = __umulhi(n, magic);
    return q * d > n ? q - 1 : q;
}

//! Vector v (elements 4v .. 4v + 3) of row r as the fp32 values of the materialized (capped, padding-zeroed) row.
__device__ __forceinline__ float4 ld4(B1Args const& a, int r, int v, bool pad)
{
    if (a.bf == nullptr && a.fr == nullptr)
    {
        return reinterpret_cast<float4 const*>(rowOf(a, r))[v];
    }
    if (pad)
    {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    size_t off;
    if (a.shards == 1)
    {
        off = static_cast<size_t>(r) * a.vloc + static_cast<size_t>(v) * 4;
    }
    else
    {
        int const sh = static_cast<int>(shardOf(static_cast<uint32_t>(v), static_cast<uint32_t>(a.vlocv), a.magicV));
        off = (static_cast<size_t>(sh) * a.Rg + r) * a.vloc + static_cast<size_t>(v - sh * a.vlocv) * 4;
    }
    if (a.fr != nullptr)
    {
        return *reinterpret_cast<float4 const*>(a.fr + off);
    }
    uint2 const raw = *reinterpret_cast<uint2 const*>(a.bf + off);
    return make_float4(__ldg(a.lut + (raw.x & 0xffffu)), __ldg(a.lut + (raw.x >> 16)), __ldg(a.lut + (raw.y & 0xffffu)),
        __ldg(a.lut + (raw.y >> 16)));
}

__device__ __forceinline__ float ld1(B1Args const& a, int r, int i, bool pad)
{
    if (a.bf == nullptr && a.fr == nullptr)
    {
        return rowOf(a, r)[i];
    }
    if (pad)
    {
        return 0.0f;
    }
    size_t off;
    if (a.shards == 1)
    {
        off = static_cast<size_t>(r) * a.vloc + i;
    }
    else
    {
        int const sh = static_cast<int>(shardOf(static_cast<uint32_t>(i), static_cast<uint32_t>(a.vloc), a.magicE));
        off = (static_cast<size_t>(sh) * a.Rg + r) * a.vloc + (i - sh * a.vloc);
    }
    if (a.fr != nullptr)
    {
        return a.fr[off];
    }
    return __ldg(a.lut + a.bf[off]);
}

__device__ __forceinline__ float tempInvOf(B1Args const& a, int r)
{
    float const temperature = a.temps[r];
    return temperature > 0.0f ? 1.0f / temperature : 1.0f / fs::kTempEpsilon;
}

__device__ __forceinline__ bool needTopP(B1Args const& a, int r)
{
    return a.topPs[r] < 1.0f;
}

//! loadRowParams's clamp of min_p (a value above 1 keeps nothing; the stock clamps on the device).
__device__ __forceinline__ float minPOf(B1Args const& a, int r)
{
    return fminf(fmaxf(a.minPs[r], 0.0f), 1.0f);
}

//! A row the stock body filters by top-k or min-p (loadRowParams's needTopK / needMinP). Such a row takes
//! strictFilterKernel (state 3) and every top-p-only kernel skips it. Always false without the filtered inputs.
__device__ __forceinline__ bool rowFiltered(B1Args const& a, int r)
{
    if (a.topKs == nullptr)
    {
        return false;
    }
    int32_t const k = a.topKs[r];
    return (k > 0 && k < a.V) || minPOf(a, r) > 0.0f;
}

//! A filtered row with top-k only (no min-p, top-p 1), when the grid descent is on: topkHistKernel /
//! topkDescendKernel find its threshold and strictFilterKernel skips it.
__device__ __forceinline__ bool rowFastTopK(B1Args const& a, int r)
{
    if (a.topKs == nullptr || !a.fastTopK)
    {
        return false;
    }
    int32_t const k = a.topKs[r];
    return k > 0 && k < a.V && !(minPOf(a, r) > 0.0f) && !needTopP(a, r);
}

// ---- stats: single-CTA family. Virtual thread t of a BLOCK-thread CTA: vectors v = t + k*BLOCK (forEachLogit, fp32,
// aligned, V % 4 == 0 asserted on the host), combineOnlineSoftmax per element in order.
__global__ void foldSingleKernel(B1Args a)
{
    pdlEnter();
    int const r = blockIdx.x;
    int const t = blockIdx.y * kFoldThreads + threadIdx.x;
    if (t >= a.vt)
    {
        return;
    }
    float const tempInv = tempInvOf(a, r);
    bool const pad = padRow(a, r);
    int const vecCount = a.V / 4;
    fs::OnlineSoftmax local{-FLT_MAX, 0.0f, 0};
    int const vt = a.vt;
    int v = t;
    // Four vectors in flight per step (loads hoisted ahead of the dependent folds); the folds run in the same
    // element order (v ascending, then j), so the state is the plain loop's bit for bit.
    for (; v + 3 * vt < vecCount; v += 4 * vt)
    {
        float4 pk[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            pk[u] = ld4(a, r, v + u * vt, pad);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            float const* e = reinterpret_cast<float const*>(&pk[u]);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                local = fs::combineOnlineSoftmax(
                    local, fs::OnlineSoftmax{__fmul_rn(e[j], tempInv), 1.0f, (v + u * vt) * 4 + j});
            }
        }
    }
    for (; v < vecCount; v += vt)
    {
        float4 const packed = ld4(a, r, v, pad);
        float const* e = reinterpret_cast<float const*>(&packed);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            local = fs::combineOnlineSoftmax(local, fs::OnlineSoftmax{__fmul_rn(e[j], tempInv), 1.0f, v * 4 + j});
        }
    }
    a.states[static_cast<size_t>(r) * a.vt + t] = local;
}

template <int BLOCK>
__global__ void reduceSingleKernel(B1Args a)
{
    pdlEnter();
    using BlockReduceOnline = cub::BlockReduce<fs::OnlineSoftmax, BLOCK>;
    __shared__ typename BlockReduceOnline::TempStorage temp;
    int const r = blockIdx.x;
    fs::OnlineSoftmax const local = a.states[static_cast<size_t>(r) * BLOCK + threadIdx.x];
    fs::OnlineSoftmax const rowStats = BlockReduceOnline(temp).Reduce(local, fs::OnlineSoftmaxOp());
    if (threadIdx.x == 0)
    {
        float* p = a.rowp + r * kRowP;
        p[0] = tempInvOf(a, r);
        p[1] = rowStats.max;
        p[5] = rowStats.sum;
        p[6] = __int_as_float(rowStats.argmax);
    }
}

// ---- stats: split family (smallBatchSplitStatsKernel's body, then the finalize's split-order merge).
__global__ void splitStatsKernel(B1Args a)
{
    pdlEnter();
    int const r = blockIdx.x / fs::kSmallBatchSplits;
    int const split = blockIdx.x % fs::kSmallBatchSplits;
    int const tid = threadIdx.x;
    float const tempInv = tempInvOf(a, r);
    int const begin = static_cast<int>(static_cast<long long>(a.V) * split / fs::kSmallBatchSplits);
    int const end = static_cast<int>(static_cast<long long>(a.V) * (split + 1) / fs::kSmallBatchSplits);
    bool const pad = padRow(a, r);
    fs::OnlineSoftmax local{-FLT_MAX, 0.0f, begin};
    for (int i = begin + tid; i < end; i += blockDim.x)
    {
        local = fs::combineOnlineSoftmax(local, fs::OnlineSoftmax{__fmul_rn(ld1(a, r, i, pad), tempInv), 1.0f, i});
    }
    using BlockReduceOnline = cub::BlockReduce<fs::OnlineSoftmax, fs::kSmallBatchSplitBlock>;
    __shared__ typename BlockReduceOnline::TempStorage temp;
    fs::OnlineSoftmax const partial = BlockReduceOnline(temp).Reduce(local, fs::OnlineSoftmaxOp());
    if (tid == 0)
    {
        a.states[static_cast<size_t>(r) * 8 + split] = partial;
    }
}

__global__ void splitMergeKernel(B1Args a)
{
    pdlEnter();
    int const r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= a.R)
    {
        return;
    }
    fs::OnlineSoftmax rowStats = a.states[static_cast<size_t>(r) * 8];
    for (int other = 1; other < fs::kSmallBatchSplits; ++other)
    {
        rowStats = fs::combineOnlineSoftmax(rowStats, a.states[static_cast<size_t>(r) * 8 + other]);
    }
    float* p = a.rowp + r * kRowP;
    p[0] = tempInvOf(a, r);
    p[1] = rowStats.max;
    p[5] = rowStats.sum;
    p[6] = __int_as_float(rowStats.argmax);
}

// ---- threshold: pass-0 histogram over the row (many CTAs per row), then the per-row descent.
__global__ void initDescKernel(B1Args a)
{
    pdlEnter();
    int const r = blockIdx.x;
    for (int b = threadIdx.x; b < fs::kRadixBuckets; b += blockDim.x)
    {
        a.hcount[r * fs::kRadixBuckets + b] = 0;
        a.hmass[r * fs::kRadixBuckets + b] = 0.0f;
    }
    if (threadIdx.x < 8)
    {
        a.desc[r * 8 + threadIdx.x] = 0u;
    }
    if (a.kdesc != nullptr)
    {
        // The grid descent's tickets, counters and histogram start at zero on every call (graph replays included).
        for (int b = threadIdx.x; b < fs::kRadixBuckets; b += blockDim.x)
        {
            a.kcount[r * fs::kRadixBuckets + b] = 0;
        }
        if (threadIdx.x < 8)
        {
            a.kdesc[r * 8 + threadIdx.x] = 0u;
        }
    }
    if (threadIdx.x == 0)
    {
        float const* p = a.rowp + r * kRowP;
        // targetMass = topP * survivingMass, survivingMass = the total (no earlier filter): the stock expressions.
        a.descf[r * 4 + 1] = a.topPs[r] * p[5];
        a.descf[r * 4 + 0] = 0.0f;
        // Pass-0 skip floor (fast descent): elements below the lower edge of the bucket holding
        // raw = 0.5 (total - target) / V weigh less than half the mass the top-p set may leave out, so the kept elements'
        // mass exceeds the target by that margin and the descent can only choose a bucket at or above the floor's
        // bucket; buckets below never enter a suffix sum above the chosen bucket. Skipping them changes no total that the
        // decision reads. 0 (no skip) when the margin is not positive.
        float const margin = p[5] - a.descf[r * 4 + 1];
        float raw = margin > 0.0f ? 0.5f * margin / static_cast<float>(a.V) : 0.0f;
        uint32_t const digit = __float_as_uint(raw) >> (32 - fs::kRadixBits);
        a.descf[r * 4 + 2] = raw > 0.0f ? __uint_as_float(digit << (32 - fs::kRadixBits)) : 0.0f;
    }
}

__global__ void hist0Kernel(B1Args a, int chunks)
{
    pdlEnter();
    int const r = blockIdx.x / chunks;
    int const c = blockIdx.x % chunks;
    if (!needTopP(a, r))
    {
        return;
    }
    __shared__ int sCount[fs::kRadixBuckets * 8];
    __shared__ float sMass[fs::kRadixBuckets * 8];
    for (int b = threadIdx.x; b < fs::kRadixBuckets * 8; b += blockDim.x)
    {
        sCount[b] = 0;
        sMass[b] = 0.0f;
    }
    __syncthreads();
    float const* p = a.rowp + r * kRowP;
    float const tempInv = p[0];
    float const maxScaled = p[1];
    int const copy = (threadIdx.x >> 5) & 7;
    float const floorW = a.descf[r * 4 + 2];
    // float4 sweep of this chunk's vectors (V % 4 == 0 asserted by the host).
    int const vecs = a.V / 4;
    int const per = (vecs + chunks - 1) / chunks;
    int const vbegin = c * per;
    int const vend = min(vecs, vbegin + per);
    float4 const* row4 = reinterpret_cast<float4 const*>(rowOf(a, r));
    float* const cand = a.cand + static_cast<size_t>(r) * kCandMax;
    for (int v = vbegin + threadIdx.x; v < vend; v += blockDim.x)
    {
        float4 const pk = row4[v];
        float const* e = reinterpret_cast<float const*>(&pk);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            float const w = __expf(__fmul_rn(e[j], tempInv) - maxScaled);
            if (w < floorW)
            {
                continue;
            }
            uint32_t const digit = __float_as_uint(w) >> (32 - fs::kRadixBits);
            atomicAdd(&sCount[copy * fs::kRadixBuckets + digit], 1);
            atomicAdd(&sMass[copy * fs::kRadixBuckets + digit], w);
            // Speculative candidates (fast descent): the weights at or above kSpecFloor, kept for passes 1..3 when
            // pass 0 chooses a bucket at or above it (no compaction sweep then).
            if (w >= kSpecFloor)
            {
                uint32_t const slot = atomicAdd(&a.desc[r * 8 + 6], 1u);
                if (slot < kCandMax)
                {
                    cand[slot] = w;
                }
            }
        }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < fs::kRadixBuckets; b += blockDim.x)
    {
        int n = 0;
        float m = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            n += sCount[k * fs::kRadixBuckets + b];
            m += sMass[k * fs::kRadixBuckets + b];
        }
        if (n != 0)
        {
            atomicAdd(&a.hcount[r * fs::kRadixBuckets + b], n);
            atomicAdd(&a.hmass[r * fs::kRadixBuckets + b], m);
        }
    }
}

//! One descent pass's decision over a histogram already in sCount / sMass [0, 256) (raw copies in [256, 512)):
//! findThreshold's Hillis-Steele suffix sums and firing rule. Returns false when pass 0 did not fire.
__device__ bool decide(int pass, int* sCount, float* sMass, uint32_t& prefix, uint32_t& mask, long long& countHi,
    float& massHi, float targetMass, int* sChosen, long long* sCountHi, float* sMassHi, int* sBucketCount, bool* sFired)
{
    int const tid = threadIdx.x;
    int const shift = 32 - fs::kRadixBits * (pass + 1);
#pragma unroll
    for (int offset = 1; offset < fs::kRadixBuckets; offset <<= 1)
    {
        int addCount = 0;
        float addMass = 0.0f;
        bool const active = tid < fs::kRadixBuckets && tid + offset < fs::kRadixBuckets;
        if (active)
        {
            addCount = sCount[tid + offset];
            addMass = sMass[tid + offset];
        }
        __syncthreads();
        if (active)
        {
            sCount[tid] += addCount;
            sMass[tid] += addMass;
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        *sChosen = -1;
    }
    __syncthreads();
    if (tid < fs::kRadixBuckets)
    {
        bool const fired = massHi + sMass[tid] > targetMass;
        if (fired)
        {
            atomicMax(sChosen, tid);
        }
    }
    __syncthreads();
    if (tid == 0)
    {
        int const chosen = *sChosen;
        *sFired = chosen >= 0;
        int const b = chosen < 0 ? 0 : chosen;
        *sChosen = b;
        *sCountHi = countHi + (b + 1 < fs::kRadixBuckets ? sCount[b + 1] : 0);
        *sMassHi = massHi + (b + 1 < fs::kRadixBuckets ? sMass[b + 1] : 0.0f);
        *sBucketCount = sCount[fs::kRadixBuckets + b];
    }
    __syncthreads();
    if (pass == 0 && !*sFired)
    {
        return false;
    }
    prefix |= static_cast<uint32_t>(*sChosen) << shift;
    mask |= static_cast<uint32_t>(fs::kRadixBuckets - 1) << shift;
    countHi = *sCountHi;
    massHi = *sMassHi;
    __syncthreads();
    return true;
}

//! Pass-0 decision (one CTA of 256 per row). desc: [0] prefix, [1] mask, [2] fired, [3] bucket count.
__global__ void decide0Kernel(B1Args a)
{
    pdlEnter();
    int const r = blockIdx.x;
    __shared__ int sCount[2 * fs::kRadixBuckets];
    __shared__ float sMass[2 * fs::kRadixBuckets];
    __shared__ int sChosen, sBucketCount;
    __shared__ long long sCountHi;
    __shared__ float sMassHi;
    __shared__ bool sFired;
    float* p = a.rowp + r * kRowP;
    if (!needTopP(a, r))
    {
        if (threadIdx.x == 0)
        {
            a.desc[r * 8 + 2] = 2u; // no filter: threshold 0, keptMass = total
        }
        return;
    }
    int const b = threadIdx.x;
    int const n = a.hcount[r * fs::kRadixBuckets + b];
    float const m = a.hmass[r * fs::kRadixBuckets + b];
    sCount[b] = n;
    sCount[fs::kRadixBuckets + b] = n;
    sMass[b] = m;
    sMass[fs::kRadixBuckets + b] = m;
    __syncthreads();
    uint32_t prefix = 0u, mask = 0u;
    long long countHi = 0;
    float massHi = 0.0f;
    bool const fired = decide(0, sCount, sMass, prefix, mask, countHi, massHi, a.descf[r * 4 + 1], &sChosen,
        &sCountHi, &sMassHi, &sBucketCount, &sFired);
    if (threadIdx.x == 0)
    {
        a.desc[r * 8 + 0] = prefix;
        a.desc[r * 8 + 1] = mask;
        a.desc[r * 8 + 2] = fired ? 1u : 0u;
        a.desc[r * 8 + 3] = static_cast<uint32_t>(sBucketCount);
        uint32_t const nSpec = a.desc[r * 8 + 6];
        bool const specOk = fired && (prefix >> (32 - fs::kRadixBits)) >= (__float_as_uint(kSpecFloor) >> (32 - fs::kRadixBits))
            && nSpec <= static_cast<uint32_t>(kCandMax);
        a.desc[r * 8 + 4] = specOk ? nSpec : 0u;
        a.desc[r * 8 + 7] = specOk ? 1u : 0u;
        a.descf[r * 4 + 0] = massHi;
        if (!fired)
        {
            p[2] = 0.0f;
        }
    }
}

//! Gather the weights in the pass-0 bucket (many CTAs per row) into cand[r] (order: any; the later passes only count
//! and sum them).
__global__ void compactKernel(B1Args a, int chunks)
{
    pdlEnter();
    int const r = blockIdx.x / chunks;
    int const c = blockIdx.x % chunks;
    if (a.desc[r * 8 + 2] != 1u || a.desc[r * 8 + 7] == 1u)
    {
        return;  // no descent, or pass 0's speculative candidates already hold the chosen bucket
    }
    uint32_t const prefix = a.desc[r * 8 + 0];
    uint32_t const mask = a.desc[r * 8 + 1];
    float const floorW = a.descf[r * 4 + 2];
    float const* p = a.rowp + r * kRowP;
    float const tempInv = p[0];
    float const maxScaled = p[1];
    int const per = (a.V + chunks - 1) / chunks;
    int const begin = c * per;
    int const end = min(a.V, begin + per);
    float const* rowLogits = rowOf(a, r);
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x)
    {
        float const w = __expf(__fmul_rn(rowLogits[i], tempInv) - maxScaled);
        if (w < floorW || (__float_as_uint(w) & mask) != prefix)
        {
            continue;
        }
        uint32_t const slot = atomicAdd(&a.desc[r * 8 + 4], 1u);
        if (slot < kCandMax)
        {
            a.cand[static_cast<size_t>(r) * kCandMax + slot] = w;
        }
    }
}

//! Passes 1..3 on the gathered weights (or on the row when they overflowed), one 1024-thread CTA per row.
__global__ void __launch_bounds__(1024) descendKernel(B1Args a)
{
    pdlEnter();
    int const r = blockIdx.x;
    if (a.desc[r * 8 + 2] != 1u)
    {
        return;
    }
    __shared__ int sCount[fs::kRadixBuckets * 16];
    __shared__ float sMass[fs::kRadixBuckets * 16];
    __shared__ int sChosen, sBucketCount;
    __shared__ long long sCountHi;
    __shared__ float sMassHi;
    __shared__ bool sFired;
    int const tid = threadIdx.x;
    uint32_t prefix = a.desc[r * 8 + 0];
    uint32_t mask = a.desc[r * 8 + 1];
    long long countHi = 0;
    float massHi = a.descf[r * 4 + 0];
    float const targetMass = a.descf[r * 4 + 1];
    uint32_t const nCand = a.desc[r * 8 + 4];
    bool const fromCand = nCand <= static_cast<uint32_t>(kCandMax);
    float const* cand = a.cand + static_cast<size_t>(r) * kCandMax;
    float const* p = a.rowp + r * kRowP;
    float const tempInv = p[0];
    float const maxScaled = p[1];
    float const* rowLogits = rowOf(a, r);
    for (int pass = 1; pass < fs::kRadixPasses; ++pass)
    {
        int const shift = 32 - fs::kRadixBits * (pass + 1);
        for (int b = tid; b < fs::kRadixBuckets * 16; b += blockDim.x)
        {
            sCount[b] = 0;
            sMass[b] = 0.0f;
        }
        __syncthreads();
        int const copy = (tid >> 5) & 15;
        int* const myCount = sCount + copy * fs::kRadixBuckets;
        float* const myMass = sMass + copy * fs::kRadixBuckets;
        if (fromCand)
        {
            for (uint32_t i = tid; i < nCand; i += blockDim.x)
            {
                float const w = cand[i];
                uint32_t const bits = __float_as_uint(w);
                if ((bits & mask) != prefix)
                {
                    continue;
                }
                uint32_t const digit = (bits >> shift) & (fs::kRadixBuckets - 1);
                atomicAdd(&myCount[digit], 1);
                atomicAdd(&myMass[digit], w);
            }
        }
        else
        {
            for (int i = tid; i < a.V; i += blockDim.x)
            {
                float const w = __expf(__fmul_rn(rowLogits[i], tempInv) - maxScaled);
                uint32_t const bits = __float_as_uint(w);
                if ((bits & mask) != prefix)
                {
                    continue;
                }
                uint32_t const digit = (bits >> shift) & (fs::kRadixBuckets - 1);
                atomicAdd(&myCount[digit], 1);
                atomicAdd(&myMass[digit], w);
            }
        }
        __syncthreads();
        for (int b = tid; b < fs::kRadixBuckets; b += blockDim.x)
        {
            int totalCount = sCount[b];
            float totalMass = sMass[b];
#pragma unroll
            for (int c = 1; c < 16; ++c)
            {
                totalCount += sCount[c * fs::kRadixBuckets + b];
                totalMass += sMass[c * fs::kRadixBuckets + b];
            }
            sCount[b] = totalCount;
            sCount[fs::kRadixBuckets + b] = totalCount;
            sMass[b] = totalMass;
            sMass[fs::kRadixBuckets + b] = totalMass;
        }
        __syncthreads();
        decide(pass, sCount, sMass, prefix, mask, countHi, massHi, targetMass, &sChosen, &sCountHi, &sMassHi,
            &sBucketCount, &sFired);
    }
    if (tid == 0)
    {
        a.rowp[r * kRowP + 2] = __uint_as_float(prefix);
        a.desc[r * 8 + 5] = fromCand ? 0u : 1u;
    }
}


// ---- Strict descent: the threshold by the stock descent code itself, on the stock CTA shapes, so the bucket masses
// take
// the stock's own (nearly stable) accumulation order. Only the exact parts (stats, kept mass) and the dense write change.
//! Single family: one BLOCK-thread CTA per row runs findThreshold exactly as fusedSamplingBody's pass 3 (top-p only,
//! no earlier filter: floor 0, target topP * total).
template <int BLOCK>
__global__ void strictSingleKernel(B1Args a)
{
    pdlEnter();
    __shared__ fs::FusedSamplingShared<BLOCK> shared;
    int const r = blockIdx.x;
    float* p = a.rowp + r * kRowP;
    if (rowFiltered(a, r))
    {
        return; // strictFilterKernel
    }
    if (!needTopP(a, r))
    {
        if (threadIdx.x == 0)
        {
            a.desc[r * 8 + 2] = 2u;
            a.desc[r * 8 + 5] = 0u;
        }
        return;
    }
    float const tempInv = p[0];
    float const maxScaled = p[1];
    float const total = p[5];
    __syncthreads();
    float const thr = fs::findThreshold<float>(rowOf(a, r), a.V, tempInv, maxScaled, 0.0f, 0, a.topPs[r] * total,
        /*byCount=*/false, shared.count, shared.mass, shared.cand, &shared.candCount, &shared.bucketCount,
        &shared.chosen, &shared.countHi, &shared.massHi, &shared.fired);
    if (threadIdx.x == 0)
    {
        p[2] = fmaxf(0.0f, thr);
        a.desc[r * 8 + 2] = 1u;
        a.desc[r * 8 + 5] = 0u;
    }
}

//! Split family, part 1: smallBatchSplitOutputKernel's pure-top-p first radix histogram, same grid / block / copies.
__global__ void strictSplitHistKernel(B1Args a)
{
    pdlEnter();
    int const r = blockIdx.x / fs::kSmallBatchSplits;
    int const split = blockIdx.x % fs::kSmallBatchSplits;
    int const tid = threadIdx.x;
    if (!needTopP(a, r) || rowFiltered(a, r))
    {
        return;
    }
    float const* rp = a.rowp + r * kRowP;
    float const tempInv = rp[0];
    float const rowMax = rp[1];
    float const* rowLogits = rowOf(a, r);
    int const splitBegin = static_cast<int>(static_cast<long long>(a.V) * split / fs::kSmallBatchSplits);
    int const splitEnd = static_cast<int>(static_cast<long long>(a.V) * (split + 1) / fs::kSmallBatchSplits);
    __shared__ int sCount[fs::kRadixBuckets * fs::kHistCopies];
    __shared__ float sMass[fs::kRadixBuckets * fs::kHistCopies];
    __syncthreads();
    for (int b = tid; b < fs::kRadixBuckets * fs::kHistCopies; b += blockDim.x)
    {
        sCount[b] = 0;
        sMass[b] = 0.0f;
    }
    __syncthreads();
    int const copy = (tid >> 5) & (fs::kHistCopies - 1);
    int* const myCount = sCount + copy * fs::kRadixBuckets;
    float* const myMass = sMass + copy * fs::kRadixBuckets;
    for (int i = splitBegin + tid; i < splitEnd; i += blockDim.x)
    {
        float const w = fs::weightOf(rowLogits, i, tempInv, rowMax);
        uint32_t const digit = __float_as_uint(w) >> (32 - fs::kRadixBits);
        atomicAdd(&myCount[digit], 1);
        atomicAdd(&myMass[digit], w);
    }
    __syncthreads();
    int* hc = a.hcount + (static_cast<size_t>(r) * fs::kSmallBatchSplits + split) * fs::kRadixBuckets;
    float* hm = a.hmass + (static_cast<size_t>(r) * fs::kSmallBatchSplits + split) * fs::kRadixBuckets;
    for (int b = tid; b < fs::kRadixBuckets; b += blockDim.x)
    {
        int totalCount = sCount[b];
        float totalMass = sMass[b];
#pragma unroll
        for (int c = 1; c < fs::kHistCopies; ++c)
        {
            totalCount += sCount[c * fs::kRadixBuckets + b];
            totalMass += sMass[c * fs::kRadixBuckets + b];
        }
        hc[b] = totalCount;
        hm[b] = totalMass;
    }
}

//! Split family, part 2: smallBatchSplitFinalizeKernel's merge (slice order) and findThreshold(firstHistogramReady).
__global__ void __launch_bounds__(fs::kWideBlock) strictSplitDescentKernel(B1Args a)
{
    pdlEnter();
    __shared__ fs::FusedSamplingShared<fs::kWideBlock> shared;
    int const r = blockIdx.x;
    int const tid = threadIdx.x;
    float* p = a.rowp + r * kRowP;
    if (rowFiltered(a, r))
    {
        return; // strictFilterKernel
    }
    if (!needTopP(a, r))
    {
        if (tid == 0)
        {
            a.desc[r * 8 + 2] = 2u;
            a.desc[r * 8 + 5] = 0u;
        }
        return;
    }
    int* const sCount = shared.count;
    float* const sMass = shared.mass;
    for (int b = tid; b < fs::kRadixBuckets; b += blockDim.x)
    {
        int totalCount = 0;
        float totalMass = 0.0f;
#pragma unroll
        for (int split = 0; split < fs::kSmallBatchSplits; ++split)
        {
            totalCount += a.hcount[(static_cast<size_t>(r) * fs::kSmallBatchSplits + split) * fs::kRadixBuckets + b];
            totalMass += a.hmass[(static_cast<size_t>(r) * fs::kSmallBatchSplits + split) * fs::kRadixBuckets + b];
        }
        sCount[b] = totalCount;
        sCount[fs::kRadixBuckets + b] = totalCount;
        sMass[b] = totalMass;
        sMass[fs::kRadixBuckets + b] = totalMass;
    }
    __syncthreads();
    float const thr = fs::findThreshold<float>(rowOf(a, r), a.V, p[0], p[1], 0.0f, 0, a.topPs[r] * p[5],
        /*byCount=*/false, sCount, sMass, shared.cand, &shared.candCount, &shared.bucketCount, &shared.chosen,
        &shared.countHi, &shared.massHi, &shared.fired, /*firstHistogramReady=*/true);
    if (tid == 0)
    {
        p[2] = thr;
        a.desc[r * 8 + 2] = 1u;
        a.desc[r * 8 + 5] = 0u;
    }
}

//! Top-k / min-p rows (filtered calls, strict): fusedSamplingBody's passes 2, 3a and 3b, statement for statement, on the
//! stock CTA shape (BLOCK = the split finalize's 1024, or the single family's BLOCK), from the stats in rowp (the split
//! finalize's PRECOMPUTED_STATS, or pass 1). Writes threshold (rowp[2]), the body's totalMass (rowp[5]: min-p's re-total
//! when min-p is on) and state 3 (keptMass by the body's rule).
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK) strictFilterKernel(B1Args a)
{
    pdlEnter();
    __shared__ fs::FusedSamplingShared<BLOCK> shared;
    int const r = blockIdx.x;
    if (!rowFiltered(a, r) || rowFastTopK(a, r))
    {
        return; // unfiltered, or a top-k-only row the grid descent handles
    }
    using BlockReduceF = cub::BlockReduce<float, BLOCK>;
    auto& temp = shared.temp;
    int const tid = threadIdx.x;
    float* p = a.rowp + r * kRowP;
    float const* rowLogits = rowOf(a, r);
    int const vocabSize = a.V;
    float const tempInv = p[0];
    float const maxScaled = p[1];
    int32_t const topK = a.topKs[r];
    float const minP = minPOf(a, r);
    float const topP = a.topPs[r];
    bool const needTopK = topK > 0 && topK < vocabSize;
    bool const needMinP = minP > 0.0f;
    bool const needTopP = topP < 1.0f;
    if (tid == 0)
    {
        shared.totalMass = p[5];
    }
    __syncthreads();

    // Pass 2 (min-p re-total).
    if (needMinP)
    {
        float localMass = 0.0f;
        fs::forEachLogit(rowLogits, vocabSize,
            [&](int, float logit)
            {
                float const w = __expf(__fmul_rn(logit, tempInv) - maxScaled);
                if (w >= minP)
                {
                    localMass += w;
                }
            });
        float const filteredMass = BlockReduceF(temp.reduceF).Sum(localMass);
        if (tid == 0)
        {
            shared.totalMass = filteredMass;
        }
        __syncthreads();
    }

    // Pass 3a (top-k over the min-p survivors).
    float threshold = needMinP ? minP : 0.0f;
    if (needTopK)
    {
        float const topKThreshold = fs::findThreshold<float>(rowLogits, vocabSize, tempInv, maxScaled, threshold,
            static_cast<long long>(topK), 0.0f, /*byCount=*/true, shared.count, shared.mass, shared.cand,
            &shared.candCount, &shared.bucketCount, &shared.chosen, &shared.countHi, &shared.massHi, &shared.fired);
        threshold = fmaxf(threshold, topKThreshold);
    }

    // Pass 3b (top-p against the surviving mass).
    if (needTopP)
    {
        if (threshold > 0.0f)
        {
            float localSurviving = 0.0f;
            fs::forEachLogit(rowLogits, vocabSize,
                [&](int, float logit)
                {
                    float const w = __expf(__fmul_rn(logit, tempInv) - maxScaled);
                    if (w >= threshold)
                    {
                        localSurviving += w;
                    }
                });
            float const survivingMass = BlockReduceF(temp.reduceF).Sum(localSurviving);
            if (tid == 0)
            {
                shared.survivingMass = survivingMass;
            }
        }
        else if (tid == 0)
        {
            shared.survivingMass = shared.totalMass;
        }
        __syncthreads();
        float const topPThreshold = fs::findThreshold<float>(rowLogits, vocabSize, tempInv, maxScaled, threshold, 0,
            topP * shared.survivingMass, /*byCount=*/false, shared.count, shared.mass, shared.cand, &shared.candCount,
            &shared.bucketCount, &shared.chosen, &shared.countHi, &shared.massHi, &shared.fired);
        threshold = fmaxf(threshold, topPThreshold);
    }
    if (tid == 0)
    {
        p[2] = threshold;
        p[5] = shared.totalMass;
        a.desc[r * 8 + 2] = 3u;
        a.desc[r * 8 + 5] = 0u;
    }
}

// ---- Top-k-only rows (filtered calls with the grid descent on). fusedSamplingBody's pass 3a for a row without min-p
// or top-p is findThreshold(byCount, k, floor 0) over the whole row. Here the same MSB-first radix descent runs with the
// row spread over many CTAs. The descent reads integer counts only, so its result depends on the multiset of weight
// bit patterns alone, not on the order of the atomics: it is the stock threshold bit for bit.
//   topkHistKernel    : the first digit's count histogram over the row (many CTAs per row); the row's last CTA makes the
//                       first-digit decision with findThreshold's rule.
//   topkDescendKernel : gathers every weight whose first digit is at or above the chosen one as (w, id) into cand /
//                       cidx (many CTAs per row); the row's last CTA runs the three remaining digits on the gathered
//                       weights (on the row when they do not fit), writes the threshold (state 3), and writes the kept
//                       fold's per-thread partials from the gathered kept weights, so keptFoldKernel skips the row.
// kdesc[r * 8 + .]: [0] histogram ticket, [1] gather ticket, [2] first digit fired, [3] prefix after the first digit,
//                   [4] count above the chosen first-digit bucket, [5] gathered count, [6] kept partials written,
//                   [7] the chosen first-digit bucket's count.
constexpr int kTopkHistBlock = 512;
constexpr int kTopkHistCopies = 4;
constexpr int kTopkDescBlock = 1024;
constexpr int kTopkDescCopies = 16;
//! The most kept weights whose kept-fold partials topkDescendKernel writes itself (more: keptFoldKernel sweeps the row).
constexpr int kKeptListCap = 1024;

//! Adds one per active lane to hist[digit], one shared atomic per distinct digit of the warp. Every lane of the warp
//! calls it (inactive lanes pass active = false).
__device__ __forceinline__ void warpCount(int* hist, uint32_t digit, bool active)
{
    uint32_t const key = active ? digit : 0xffffffffu;
    unsigned const peers = __match_any_sync(0xffffffffu, key);
    if (active && static_cast<int>(threadIdx.x & 31) == __ffs(peers) - 1)
    {
        atomicAdd(&hist[digit], __popc(peers));
    }
}

//! One digit decision of findThreshold by count over the bucket counts in sCount [0, 256) (raw copies in [256, 512)):
//! descending suffix sums, the largest bucket where the count above plus the suffix reaches targetCount, and the
//! bookkeeping of the next digit. Every thread of the block calls it. Returns false when the first digit did not fire.
__device__ bool decideCount(int pass, int* sCount, uint32_t& prefix, uint32_t& mask, long long& countHi,
    long long targetCount, int* sChosen, long long* sCountHi, int* sBucketCount, bool* sFired)
{
    int const tid = threadIdx.x;
    int const shift = 32 - fs::kRadixBits * (pass + 1);
#pragma unroll
    for (int offset = 1; offset < fs::kRadixBuckets; offset <<= 1)
    {
        int addCount = 0;
        bool const active = tid < fs::kRadixBuckets && tid + offset < fs::kRadixBuckets;
        if (active)
        {
            addCount = sCount[tid + offset];
        }
        __syncthreads();
        if (active)
        {
            sCount[tid] += addCount;
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        *sChosen = -1;
    }
    __syncthreads();
    if (tid < fs::kRadixBuckets && countHi + sCount[tid] >= targetCount)
    {
        atomicMax(sChosen, tid);
    }
    __syncthreads();
    if (tid == 0)
    {
        int const chosen = *sChosen;
        *sFired = chosen >= 0;
        int const b = chosen < 0 ? 0 : chosen;
        *sChosen = b;
        *sCountHi = countHi + (b + 1 < fs::kRadixBuckets ? sCount[b + 1] : 0);
        *sBucketCount = sCount[fs::kRadixBuckets + b];
    }
    __syncthreads();
    if (pass == 0 && !*sFired)
    {
        return false;
    }
    prefix |= static_cast<uint32_t>(*sChosen) << shift;
    mask |= static_cast<uint32_t>(fs::kRadixBuckets - 1) << shift;
    countHi = *sCountHi;
    __syncthreads();
    return true;
}

//! First digit of a top-k-only row's descent: count histogram over this CTA's slice of the row, merged into kcount; the
//! row's last CTA decides the first digit.
__global__ void __launch_bounds__(kTopkHistBlock) topkHistKernel(B1Args a, int chunks)
{
    pdlEnter();
    int const r = blockIdx.x / chunks;
    int const c = blockIdx.x % chunks;
    if (!rowFastTopK(a, r))
    {
        return;
    }
    __shared__ int sCount[fs::kRadixBuckets * kTopkHistCopies];
    __shared__ int sChosen, sBucketCount;
    __shared__ long long sCountHi;
    __shared__ bool sFired, sLast;
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    for (int b = tid; b < fs::kRadixBuckets * kTopkHistCopies; b += blockDim.x)
    {
        sCount[b] = 0;
    }
    __syncthreads();
    float* p = a.rowp + r * kRowP;
    float const tempInv = p[0];
    float const maxScaled = p[1];
    int* const myCount = sCount + ((tid >> 5) & (kTopkHistCopies - 1)) * fs::kRadixBuckets;
    int const vecs = a.V / 4;
    int const per = (vecs + chunks - 1) / chunks;
    int const vbegin = c * per;
    int const vend = min(vecs, vbegin + per);
    float4 const* row4 = reinterpret_cast<float4 const*>(rowOf(a, r));
    // Warp-uniform trip count (lanes past the end are inactive), so the warp-wide match in warpCount is safe.
    for (int v0 = vbegin + (tid - lane); v0 < vend; v0 += blockDim.x)
    {
        int const v = v0 + lane;
        bool const valid = v < vend;
        float4 const pk = valid ? row4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float const* e = reinterpret_cast<float const*>(&pk);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            float const w = __expf(__fmul_rn(e[j], tempInv) - maxScaled);
            warpCount(myCount, __float_as_uint(w) >> (32 - fs::kRadixBits), valid);
        }
    }
    __syncthreads();
    for (int b = tid; b < fs::kRadixBuckets; b += blockDim.x)
    {
        int n = 0;
#pragma unroll
        for (int k = 0; k < kTopkHistCopies; ++k)
        {
            n += sCount[k * fs::kRadixBuckets + b];
        }
        if (n != 0)
        {
            atomicAdd(&a.kcount[r * fs::kRadixBuckets + b], n);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0)
    {
        sLast = atomicAdd(&a.kdesc[r * 8 + 0], 1u) == static_cast<uint32_t>(chunks - 1);
    }
    __syncthreads();
    if (!sLast)
    {
        return;
    }
    __threadfence();
    // The row's last CTA: every slice's counts are in kcount (device-scope atomics; read through L2).
    if (tid < fs::kRadixBuckets)
    {
        int const n = __ldcg(&a.kcount[r * fs::kRadixBuckets + tid]);
        sCount[tid] = n;
        sCount[fs::kRadixBuckets + tid] = n;
    }
    __syncthreads();
    uint32_t prefix = 0u, mask = 0u;
    long long countHi = 0;
    bool const fired = decideCount(0, sCount, prefix, mask, countHi, static_cast<long long>(a.topKs[r]), &sChosen,
        &sCountHi, &sBucketCount, &sFired);
    if (tid == 0)
    {
        a.kdesc[r * 8 + 2] = fired ? 1u : 0u;
        a.kdesc[r * 8 + 3] = prefix;
        a.kdesc[r * 8 + 4] = static_cast<uint32_t>(countHi);
        a.kdesc[r * 8 + 7] = static_cast<uint32_t>(sBucketCount);
        if (!fired)
        {
            // findThreshold returns 0 (the filter keeps everything): threshold 0, keptMass = totalMass.
            p[2] = 0.0f;
            a.desc[r * 8 + 2] = 3u;
            a.desc[r * 8 + 5] = 0u;
        }
    }
}

//! Gather of a top-k-only row's weights at or above the chosen first digit (many CTAs per row), then, in the row's last
//! CTA, the remaining three digits, the threshold and the kept partials.
__global__ void __launch_bounds__(kTopkDescBlock) topkDescendKernel(B1Args a, int chunks)
{
    pdlEnter();
    int const r = blockIdx.x / chunks;
    int const c = blockIdx.x % chunks;
    if (!rowFastTopK(a, r) || a.kdesc[r * 8 + 2] != 1u)
    {
        return;
    }
    __shared__ int sCount[fs::kRadixBuckets * kTopkDescCopies];
    __shared__ int sChosen, sBucketCount, sKeptCount;
    __shared__ long long sCountHi;
    __shared__ bool sFired, sLast;
    __shared__ int sKeptId[kKeptListCap];
    __shared__ float sKeptW[kKeptListCap];
    __shared__ int sSortedId[kKeptListCap];
    __shared__ float sSortedW[kKeptListCap];
    int const tid = threadIdx.x;
    int const lane = tid & 31;
    uint32_t* const kd = a.kdesc + r * 8;
    uint32_t const prefix0 = kd[3];
    long long const countHi0 = kd[4];
    long long const need = countHi0 + static_cast<long long>(kd[7]);
    bool const fits = need <= static_cast<long long>(kCandMax);
    uint32_t const firstDigit = prefix0 >> (32 - fs::kRadixBits);
    float* const cand = a.cand + static_cast<size_t>(r) * kCandMax;
    int* const cidx = a.cidx + static_cast<size_t>(r) * kCandMax;
    float* p = a.rowp + r * kRowP;
    float const tempInv = p[0];
    float const maxScaled = p[1];
    int const vecs = a.V / 4;
    float4 const* row4 = reinterpret_cast<float4 const*>(rowOf(a, r));
    if (fits)
    {
        int const per = (vecs + chunks - 1) / chunks;
        int const vbegin = c * per;
        int const vend = min(vecs, vbegin + per);
        for (int v0 = vbegin + (tid - lane); v0 < vend; v0 += blockDim.x)
        {
            int const v = v0 + lane;
            bool const valid = v < vend;
            float4 const pk = valid ? row4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float const* e = reinterpret_cast<float const*>(&pk);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                float const w = __expf(__fmul_rn(e[j], tempInv) - maxScaled);
                bool const take = valid && (__float_as_uint(w) >> (32 - fs::kRadixBits)) >= firstDigit;
                unsigned const ballot = __ballot_sync(0xffffffffu, take);
                if (ballot != 0u)
                {
                    uint32_t base = 0u;
                    if (lane == 0)
                    {
                        base = atomicAdd(&kd[5], static_cast<uint32_t>(__popc(ballot)));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (take)
                    {
                        uint32_t const slot = base + static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
                        if (slot < static_cast<uint32_t>(kCandMax))
                        {
                            cand[slot] = w;
                            cidx[slot] = v * 4 + j;
                        }
                    }
                }
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0)
    {
        sLast = atomicAdd(&kd[1], 1u) == static_cast<uint32_t>(chunks - 1);
    }
    __syncthreads();
    if (!sLast)
    {
        return;
    }
    __threadfence();
    // The row's last CTA. The gather holds exactly the counted elements unless the row did not fit.
    uint32_t const nCand = __ldcg(&kd[5]);
    bool const fromCand = fits && static_cast<long long>(nCand) == need;
    uint32_t prefix = prefix0;
    uint32_t mask = static_cast<uint32_t>(fs::kRadixBuckets - 1) << (32 - fs::kRadixBits);
    long long countHi = countHi0;
    long long const targetCount = static_cast<long long>(a.topKs[r]);
    int* const myCount = sCount + ((tid >> 5) & (kTopkDescCopies - 1)) * fs::kRadixBuckets;
    for (int pass = 1; pass < fs::kRadixPasses; ++pass)
    {
        int const shift = 32 - fs::kRadixBits * (pass + 1);
        for (int b = tid; b < fs::kRadixBuckets * kTopkDescCopies; b += blockDim.x)
        {
            sCount[b] = 0;
        }
        __syncthreads();
        if (fromCand)
        {
            for (int i0 = tid - lane; i0 < static_cast<int>(nCand); i0 += blockDim.x)
            {
                int const i = i0 + lane;
                bool const valid = i < static_cast<int>(nCand);
                uint32_t const bits = valid ? __float_as_uint(__ldcg(cand + i)) : 0u;
                warpCount(myCount, (bits >> shift) & (fs::kRadixBuckets - 1), valid && (bits & mask) == prefix);
            }
        }
        else
        {
            for (int v0 = tid - lane; v0 < vecs; v0 += blockDim.x)
            {
                int const v = v0 + lane;
                bool const valid = v < vecs;
                float4 const pk = valid ? row4[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float const* e = reinterpret_cast<float const*>(&pk);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    uint32_t const bits = __float_as_uint(__expf(__fmul_rn(e[j], tempInv) - maxScaled));
                    warpCount(myCount, (bits >> shift) & (fs::kRadixBuckets - 1), valid && (bits & mask) == prefix);
                }
            }
        }
        __syncthreads();
        for (int b = tid; b < fs::kRadixBuckets; b += blockDim.x)
        {
            int total = sCount[b];
#pragma unroll
            for (int k = 1; k < kTopkDescCopies; ++k)
            {
                total += sCount[k * fs::kRadixBuckets + b];
            }
            sCount[b] = total;
            sCount[fs::kRadixBuckets + b] = total;
        }
        __syncthreads();
        decideCount(pass, sCount, prefix, mask, countHi, targetCount, &sChosen, &sCountHi, &sBucketCount, &sFired);
    }
    // The body: threshold = max(0, topKThreshold) (fmaxf: a NaN descent result gives 0, as there).
    float const threshold = fmaxf(0.0f, __uint_as_float(prefix));
    // Kept partials: virtual thread t of the family's kept fold (vt threads, forEachLogit order) sums the kept weights of
    // its vectors (id / 4 = t mod vt) in id order. Every kept weight (w >= threshold) has a first digit at or above the
    // chosen one, so it is in the gather; ids are sorted by rank, then each virtual thread adds its own in that order.
    bool wrote = false;
    if (fromCand && threshold > 0.0f)
    {
        if (tid == 0)
        {
            sKeptCount = 0;
        }
        __syncthreads();
        for (int i = tid; i < static_cast<int>(nCand); i += blockDim.x)
        {
            float const w = __ldcg(cand + i);
            if (w >= threshold)
            {
                int const s = atomicAdd(&sKeptCount, 1);
                if (s < kKeptListCap)
                {
                    sKeptW[s] = w;
                    sKeptId[s] = __ldcg(cidx + i);
                }
            }
        }
        __syncthreads();
        int const n = sKeptCount;
        if (n <= kKeptListCap)
        {
            for (int e = tid; e < n; e += blockDim.x)
            {
                int const id = sKeptId[e];
                int rank = 0;
                for (int j = 0; j < n; ++j)
                {
                    rank += sKeptId[j] < id ? 1 : 0;
                }
                sSortedId[rank] = id;
                sSortedW[rank] = sKeptW[e];
            }
            __syncthreads();
            int const vt = a.vt;
            for (int t = tid; t < vt; t += blockDim.x)
            {
                float localKept = 0.0f;
                for (int j = 0; j < n; ++j)
                {
                    if (((sSortedId[j] >> 2) & (vt - 1)) == t)
                    {
                        localKept += sSortedW[j];
                    }
                }
                a.partial[static_cast<size_t>(r) * vt + t] = localKept;
            }
            wrote = true;
        }
    }
    if (tid == 0)
    {
        p[2] = threshold;
        a.desc[r * 8 + 2] = 3u;
        a.desc[r * 8 + 5] = 0u;
        kd[6] = wrote ? 1u : 0u;
    }
}

//! Whether keptReduceKernel's stock rule reads the kept sum of a row: split family unless no filter (state 2); single
//! family only when a filter set a positive threshold. Otherwise keptMass = total and the sum is dead.
__device__ __forceinline__ bool keptUsed(B1Args const& a, uint32_t state, float threshold)
{
    if (state == 3u)
    {
        return threshold > 0.0f; // filtered rows: the body's pass 4 (split: the finalize runs the body too)
    }
    return a.split ? state != 2u : threshold > 0.0f;
}

//! The threshold a row's state carries: descended (1) or filtered (3); otherwise 0.
__device__ __forceinline__ float stateThreshold(uint32_t state, float const* p)
{
    return state == 1u || state == 3u ? p[2] : 0.0f;
}

//! BF16 source: materialize the fp32 row of each top-p row into the scratch the descents read (top_p 1 rows: nothing).
__global__ void capRowsKernel(B1Args a, float* scratch, int chunks)
{
    pdlEnter();
    int const r = blockIdx.x / chunks;
    int const c = blockIdx.x % chunks;
    if (!needTopP(a, r) && !rowFiltered(a, r))
    {
        return;
    }
    bool const pad = padRow(a, r);
    int const vecs = a.V / 4;
    int const per = (vecs + chunks - 1) / chunks;
    int const end = min(vecs, (c + 1) * per);
    float4* out = reinterpret_cast<float4*>(scratch + static_cast<size_t>(r) * a.V);
    for (int v = c * per + threadIdx.x; v < end; v += blockDim.x)
    {
        out[v] = ld4(a, r, v, pad);
    }
}

// ---- kept mass: virtual thread t of the family's kept fold (single: BLOCK; split finalize: 1024), forEachLogit order.
__global__ void keptFoldKernel(B1Args a, int vtKept)
{
    pdlEnter();
    int const r = blockIdx.x;
    int const t = blockIdx.y * kFoldThreads + threadIdx.x;
    if (t >= vtKept)
    {
        return;
    }
    if (a.kdesc != nullptr && a.kdesc[r * 8 + 6] == 1u)
    {
        return; // topkDescendKernel already wrote this row's partials from its gathered kept weights
    }
    float const* p = a.rowp + r * kRowP;
    uint32_t const state = a.desc[r * 8 + 2];
    // threshold: 0 when pass 0 did not fire or the row has no filter
    float const threshold = stateThreshold(state, p);
    if (!keptUsed(a, state, threshold))
    {
        return; // the stock rule takes keptMass = total for this row: the kept sum is never read
    }
    float const tempInv = p[0];
    float const maxScaled = p[1];
    bool const pad = padRow(a, r);
    int const vecCount = a.V / 4;
    float localKept = 0.0f;
    int v = t;
    for (; v + 3 * vtKept < vecCount; v += 4 * vtKept)
    {
        float4 pk[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            pk[u] = ld4(a, r, v + u * vtKept, pad);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
        {
            float const* e = reinterpret_cast<float const*>(&pk[u]);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                float const w = __expf(__fmul_rn(e[j], tempInv) - maxScaled);
                if (w >= threshold)
                {
                    localKept += w;
                }
            }
        }
    }
    for (; v < vecCount; v += vtKept)
    {
        float4 const packed = ld4(a, r, v, pad);
        float const* e = reinterpret_cast<float const*>(&packed);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            float const w = __expf(__fmul_rn(e[j], tempInv) - maxScaled);
            if (w >= threshold)
            {
                localKept += w;
            }
        }
    }
    a.partial[static_cast<size_t>(r) * vtKept + t] = localKept;
}

template <int BLOCK>
__global__ void keptReduceKernel(B1Args a)
{
    pdlEnter();
    using BlockReduceF = cub::BlockReduce<float, BLOCK>;
    __shared__ typename BlockReduceF::TempStorage temp;
    int const r = blockIdx.x;
    float* p = a.rowp + r * kRowP;
    uint32_t const state = a.desc[r * 8 + 2];
    bool const used = keptUsed(a, state, stateThreshold(state, p)); // uniform per CTA
    float const kept = used ? BlockReduceF(temp).Sum(a.partial[static_cast<size_t>(r) * BLOCK + threadIdx.x]) : 0.0f;
    if (threadIdx.x == 0)
    {
        float threshold = stateThreshold(state, p);
        float const total = p[5]; // filtered rows: the body's totalMass (min-p's re-total)
        float keptMass;
        if (a.split && state != 3u)
        {
            if (state == 2u)
            {
                keptMass = total; // split, no filter: p = w * (1 / rowStats.sum)
                threshold = 0.0f;
            }
            else
            {
                keptMass = kept; // split top-p: always the 1024-thread kept sum (threshold 0 when pass 0 did not fire)
                if (!(keptMass > 0.0f))
                {
                    threshold = 0.0f;
                    keptMass = total;
                }
            }
        }
        else
        {
            keptMass = threshold > 0.0f ? kept : total; // single, and filtered rows: pass 4 only when a filter set a threshold
            if (!(keptMass > 0.0f))
            {
                keptMass = total;
                threshold = 0.0f;
            }
        }
        p[2] = threshold;
        p[4] = keptMass;
        p[3] = 1.0f / keptMass;
        p[7] = __int_as_float(static_cast<int>(state) | (a.desc[r * 8 + 5] << 4));
    }
}

//! Dense p from the row parameters, the stock statement (reference for the fast-math chain's PTX path).
__global__ void denseKernel(float const* logits, float const* rowp, float* out, int V)
{
    int const r = blockIdx.y;
    float const* p = rowp + r * kRowP;
    float const tempInv = p[0], maxScaled = p[1], threshold = p[2], scale = p[3];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
    {
        float const w = fs::weightOf(logits + static_cast<size_t>(r) * V, i, tempInv, maxScaled);
        out[static_cast<size_t>(r) * V + i] = w >= threshold ? w * scale : 0.0f;
    }
}

//! Launches the row-parameter kernels on `a` (a.logits / a.bf set by the caller); R rows of V; returns rowp.
at::Tensor b1Run(B1Args a, at::TensorOptions fo, int R, int V, at::Tensor const& temps, at::Tensor const& topPs,
    int64_t familyRows, bool strict, int device, at::Tensor const* scratch)
{
    TORCH_CHECK(V % 4 == 0 && V >= fs::kSmallBatchSplitMinVocab, "V must be a multiple of 4 and >= 65536");
    TORCH_CHECK(temps.scalar_type() == at::kFloat && topPs.scalar_type() == at::kFloat && temps.numel() >= R
        && topPs.numel() >= R);
    auto stream = at::cuda::getCurrentCUDAStream();
    bool const split = familyRows <= fs::kSmallBatchSplitMaxRows;
    int const vt = split ? 1024 : (familyRows <= fs::kWideBlockMaxRows ? 1024 : 512);
    auto rowp = at::zeros({R, kRowP}, fo);
    auto states = at::empty({R, (split ? 8 : vt) * 3}, fo);
    auto partial = at::empty({R, vt}, fo);
    auto hcount = at::empty({R, 8 * 256}, fo.dtype(at::kInt));
    auto hmass = at::empty({R, 8 * 256}, fo);
    auto desc = at::empty({R, 8}, fo.dtype(at::kInt));
    auto descf = at::empty({R, 4}, fo);
    auto cand = at::empty({R, kCandMax}, fo);
    TORCH_CHECK(a.topKs == nullptr || strict, "filtered rows (top-k / min-p) need the strict threshold");
    bool const fastTopK = a.topKs != nullptr && a.fastTopK != 0;
    a.fastTopK = fastTopK ? 1 : 0;
    at::Tensor kdesc, kcount, cidx;
    if (fastTopK)
    {
        kdesc = at::empty({R, 8}, fo.dtype(at::kInt));
        kcount = at::empty({R, fs::kRadixBuckets}, fo.dtype(at::kInt));
        cidx = at::empty({R, kCandMax}, fo.dtype(at::kInt));
        a.kdesc = reinterpret_cast<uint32_t*>(kdesc.data_ptr<int>());
        a.kcount = kcount.data_ptr<int>();
        a.cidx = cidx.data_ptr<int>();
    }
    a.temps = temps.data_ptr<float>();
    a.topPs = topPs.data_ptr<float>();
    a.R = R;
    a.V = V;
    a.vt = vt;
    a.split = split ? 1 : 0;
    a.rowp = rowp.data_ptr<float>();
    a.states = reinterpret_cast<fs::OnlineSoftmax*>(states.data_ptr<float>());
    a.partial = partial.data_ptr<float>();
    a.hcount = hcount.data_ptr<int>();
    a.hmass = hmass.data_ptr<float>();
    a.desc = reinterpret_cast<uint32_t*>(desc.data_ptr<int>());
    a.descf = descf.data_ptr<float>();
    a.cand = cand.data_ptr<float>();
    if (split)
    {
        rsxLaunch(splitStatsKernel, dim3(R * fs::kSmallBatchSplits), dim3(fs::kSmallBatchSplitBlock), stream, a);
        rsxLaunch(splitMergeKernel, dim3((R + 127) / 128), dim3(128), stream, a);
    }
    else
    {
        rsxLaunch(foldSingleKernel, dim3(dim3(R, vt / kFoldThreads)), dim3(kFoldThreads), stream, a);
        if (vt == 1024)
        {
            rsxLaunch(reduceSingleKernel<1024>, dim3(R), dim3(1024), stream, a);
        }
        else
        {
            rsxLaunch(reduceSingleKernel<512>, dim3(R), dim3(512), stream, a);
        }
    }
    rsxLaunch(initDescKernel, dim3(R), dim3(256), stream, a);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    int const chunks = std::max(1, std::min(16, (4 * sms + R - 1) / R));
    if (scratch != nullptr)
    {
        rsxLaunch(capRowsKernel, dim3(R * chunks), dim3(256), stream, a, scratch->data_ptr<float>(), chunks);
    }
    if (strict)
    {
        if (split)
        {
            rsxLaunch(strictSplitHistKernel, dim3(R * fs::kSmallBatchSplits), dim3(fs::kSmallBatchSplitBlock), stream, a);
            rsxLaunch(strictSplitDescentKernel, dim3(R), dim3(fs::kWideBlock), stream, a);
        }
        else if (vt == 1024)
        {
            rsxLaunch(strictSingleKernel<1024>, dim3(R), dim3(1024), stream, a);
        }
        else
        {
            rsxLaunch(strictSingleKernel<512>, dim3(R), dim3(512), stream, a);
        }
        if (a.topKs != nullptr)
        {
            if (fastTopK)
            {
                // Top-k-only rows: the count descent over many CTAs per row (same threshold, integer counts).
                int const histChunks = std::max(1, std::min(16, (4 * sms + R - 1) / R));
                rsxLaunch(topkHistKernel, dim3(R * histChunks), dim3(kTopkHistBlock), stream, a, histChunks);
                int const descChunks = std::max(1, std::min(16, (2 * sms + R - 1) / R));
                rsxLaunch(topkDescendKernel, dim3(R * descChunks), dim3(kTopkDescBlock), stream, a, descChunks);
            }
            // The other top-k / min-p rows: the body's passes on its own CTA shape (split: the finalize's 1024 threads).
            if (split || vt == 1024)
            {
                rsxLaunch(strictFilterKernel<1024>, dim3(R), dim3(1024), stream, a);
            }
            else
            {
                rsxLaunch(strictFilterKernel<512>, dim3(R), dim3(512), stream, a);
            }
        }
    }
    else
    {
        rsxLaunch(hist0Kernel, dim3(R * chunks), dim3(kHistBlock), stream, a, chunks);
        rsxLaunch(decide0Kernel, dim3(R), dim3(256), stream, a);
        rsxLaunch(compactKernel, dim3(R * chunks), dim3(kHistBlock), stream, a, chunks);
        rsxLaunch(descendKernel, dim3(R), dim3(1024), stream, a);
    }
    rsxLaunch(keptFoldKernel, dim3(dim3(R, vt / kFoldThreads)), dim3(kFoldThreads), stream, a, vt);
    if (vt == 1024)
    {
        rsxLaunch(keptReduceKernel<1024>, dim3(R), dim3(1024), stream, a);
    }
    else
    {
        rsxLaunch(keptReduceKernel<512>, dim3(R), dim3(512), stream, a);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return rowp;
}

B1Args b1Blank()
{
    B1Args a{};
    a.bf = nullptr;
    a.lut = nullptr;
    a.fr = nullptr;
    a.shards = 1;
    a.padSlots = nullptr;
    a.dummy = -1;
    a.rpr = 1;
    a.topKs = nullptr;
    a.minPs = nullptr;
    a.fastTopK = 0;
    a.kdesc = nullptr;
    a.kcount = nullptr;
    a.cidx = nullptr;
    return a;
}

at::Tensor b1RowParamsImpl(at::Tensor const& logits, at::Tensor const& temps, at::Tensor const* topKs,
    at::Tensor const& topPs, at::Tensor const* minPs, int64_t familyRows, bool strict, bool fastTopK = false)
{
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.dim() == 2 && logits.is_contiguous());
    TORCH_CHECK(reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0, "logits must be 16-byte aligned");
    at::cuda::CUDAGuard guard(logits.device());
    B1Args a = b1Blank();
    if (topKs != nullptr)
    {
        int64_t const R = logits.size(0);
        TORCH_CHECK(minPs != nullptr);
        TORCH_CHECK(topKs->is_cuda() && topKs->scalar_type() == at::kInt && topKs->dim() == 1 && topKs->is_contiguous()
            && topKs->numel() >= R, "top_ks: int32 [>= rows] contiguous");
        TORCH_CHECK(minPs->is_cuda() && minPs->scalar_type() == at::kFloat && minPs->dim() == 1 && minPs->is_contiguous()
            && minPs->numel() >= R, "min_ps: fp32 [>= rows] contiguous");
        a.topKs = topKs->data_ptr<int32_t>();
        a.minPs = minPs->data_ptr<float>();
        a.fastTopK = fastTopK ? 1 : 0;
    }
    a.logits = logits.data_ptr<float>();
    int const V = static_cast<int>(logits.size(1));
    a.vloc = V;
    a.vlocv = V / 4;
    a.Rg = static_cast<int>(logits.size(0));
    return b1Run(a, logits.options(), static_cast<int>(logits.size(0)), V, temps, topPs, familyRows, strict,
        logits.get_device(), nullptr);
}

at::Tensor b1RowParams(at::Tensor const& logits, at::Tensor const& temps, at::Tensor const& topPs, int64_t familyRows,
    bool strict)
{
    return b1RowParamsImpl(logits, temps, nullptr, topPs, nullptr, familyRows, strict);
}

//! row_params with the rows' top-k and min-p. filtered = false: exactly row_params (today's launches); true: plus
//! strictFilterKernel for the top-k / min-p rows (strict only). fast_top_k (filtered only): rows with top-k alone (no
//! min-p, top-p 1) take the count descent over many CTAs per row (topkHistKernel / topkDescendKernel) instead of
//! strictFilterKernel's one CTA per row; the threshold and every row parameter are the same bits.
at::Tensor b1RowParamsF(at::Tensor const& logits, at::Tensor const& temps, at::Tensor const& topKs,
    at::Tensor const& topPs, at::Tensor const& minPs, int64_t familyRows, bool strict, bool filtered, bool fastTopK)
{
    if (!filtered)
    {
        return b1RowParamsImpl(logits, temps, nullptr, topPs, nullptr, familyRows, strict);
    }
    return b1RowParamsImpl(logits, temps, &topKs, topPs, &minPs, familyRows, strict, fastTopK);
}

//! Row parameters from the UNCAPPED BF16 gathered logits. bf: [shards * Rg, vloc] contiguous BF16 (shards = 1: the
//! [Rg, V] row-major tensor; > 1: the raw all-gather output, shard s's [Rg, vloc] block at s); rows <= Rg are used.
//! lut: [65536] fp32. pad_slots (int64 [rows / rows_per_req]) + dummy: padding rows read +0.0 (None: no padding rows).
//! The source of the bf ops: BF16 bit patterns read through `lut`, or the stock-capped FP32 values (raw32; lut unused),
//! both [shards * Rg, vloc] contiguous (shard s's [Rg, vloc] block at s).
void b1Source(B1Args& a, at::Tensor const& src, at::Tensor const& lut, int64_t shards)
{
    TORCH_CHECK(src.is_cuda() && src.dim() == 2 && src.is_contiguous());
    TORCH_CHECK(shards >= 1 && src.size(0) % shards == 0);
    if (src.scalar_type() == at::kFloat)
    {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(src.data_ptr()) % 16 == 0, "fp32 source must be 16-byte aligned");
        a.fr = src.data_ptr<float>();
    }
    else
    {
        TORCH_CHECK(src.scalar_type() == at::kBFloat16, "source must be BF16 or FP32 (raw32)");
        TORCH_CHECK(lut.is_cuda() && lut.scalar_type() == at::kFloat && lut.numel() == 65536 && lut.is_contiguous());
        TORCH_CHECK(reinterpret_cast<uintptr_t>(src.data_ptr()) % 8 == 0, "bf must be 8-byte aligned");
        a.bf = reinterpret_cast<uint16_t const*>(src.data_ptr());
        a.lut = lut.data_ptr<float>();
    }
    a.shards = static_cast<int>(shards);
    a.Rg = static_cast<int>(src.size(0) / shards);
    a.vloc = static_cast<int>(src.size(1));
    TORCH_CHECK(a.vloc % 4 == 0, "vloc % 4");
    a.vlocv = a.vloc / 4;
    a.magicV = static_cast<uint32_t>(((uint64_t{1} << 32) + a.vlocv - 1) / a.vlocv);
    a.magicE = static_cast<uint32_t>(((uint64_t{1} << 32) + a.vloc - 1) / a.vloc);
}

at::Tensor b1RowParamsBf(at::Tensor const& bf, at::Tensor const& lut, int64_t shards, int64_t rows,
    c10::optional<at::Tensor> const& padSlots, int64_t dummy, int64_t rowsPerReq, at::Tensor const& temps,
    at::Tensor const& topPs, int64_t familyRows, bool strict)
{
    at::cuda::CUDAGuard guard(bf.device());
    B1Args a = b1Blank();
    b1Source(a, bf, lut, shards);
    int const Rg = a.Rg;
    int const vloc = a.vloc;
    TORCH_CHECK(rows >= 1 && rows <= Rg, "rows <= Rg");
    if (padSlots.has_value() && padSlots->defined())
    {
        TORCH_CHECK(padSlots->is_cuda() && padSlots->scalar_type() == at::kLong && padSlots->is_contiguous()
            && rowsPerReq >= 1 && padSlots->numel() * rowsPerReq >= rows);
        a.padSlots = padSlots->data_ptr<int64_t>();
        a.dummy = dummy;
        a.rpr = static_cast<int>(rowsPerReq);
    }
    int const R = static_cast<int>(rows);
    int const V = static_cast<int>(shards) * vloc;
    auto fo = at::TensorOptions().dtype(at::kFloat).device(bf.device());
    auto scratch = at::empty({R, V}, fo);
    a.logits = scratch.data_ptr<float>();
    return b1Run(a, fo, R, V, temps, topPs, familyRows, strict, bf.get_device(), &scratch);
}

//! BF16-source test helper: the fp32 rows the accessor reads (materialized; reference = the stock cap + zero fill).
at::Tensor b1Materialize(at::Tensor const& bf, at::Tensor const& lut, int64_t shards, int64_t rows,
    c10::optional<at::Tensor> const& padSlots, int64_t dummy, int64_t rowsPerReq)
{
    at::cuda::CUDAGuard guard(bf.device());
    B1Args a = b1Blank();
    b1Source(a, bf, lut, shards);
    if (padSlots.has_value() && padSlots->defined())
    {
        a.padSlots = padSlots->data_ptr<int64_t>();
        a.dummy = dummy;
        a.rpr = static_cast<int>(rowsPerReq);
    }
    int const R = static_cast<int>(rows);
    a.R = R;
    a.V = a.shards * a.vloc;
    auto ones = at::zeros({R}, at::TensorOptions().dtype(at::kFloat).device(bf.device())); // top_p 0 < 1: every row "needs top-p" -> capRowsKernel writes it
    a.topPs = ones.data_ptr<float>();
    auto out = at::empty({R, a.V}, at::TensorOptions().dtype(at::kFloat).device(bf.device()));
    rsxLaunch(capRowsKernel, dim3(R * 4), dim3(256), at::cuda::getCurrentCUDAStream(), a, out.data_ptr<float>(), 4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor b1Dense(at::Tensor const& logits, at::Tensor const& rowp)
{
    int const R = static_cast<int>(logits.size(0));
    int const V = static_cast<int>(logits.size(1));
    auto out = at::empty_like(logits);
    denseKernel<<<dim3(64, R), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        logits.data_ptr<float>(), rowp.data_ptr<float>(), out.data_ptr<float>(), V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

} // namespace

TORCH_LIBRARY(rsx_b1, m)
{
    m.def("row_params(Tensor logits, Tensor temps, Tensor top_ps, int family_rows, bool strict) -> Tensor");
    m.def("row_params_f(Tensor logits, Tensor temps, Tensor top_ks, Tensor top_ps, Tensor min_ps, int family_rows, "
          "bool strict, bool filtered, bool fast_top_k=True) -> Tensor");
    m.def("row_params_bf(Tensor bf, Tensor lut, int shards, int rows, Tensor? pad_slots, int dummy, int rows_per_req, "
          "Tensor temps, Tensor top_ps, int family_rows, bool strict) -> Tensor");
    m.def("materialize_bf(Tensor bf, Tensor lut, int shards, int rows, Tensor? pad_slots, int dummy, int rows_per_req) -> "
          "Tensor");
    m.def("dense(Tensor logits, Tensor rowp) -> Tensor");
}

TORCH_LIBRARY_IMPL(rsx_b1, CUDA, m)
{
    m.impl("row_params", &b1RowParams);
    m.impl("row_params_f", &b1RowParamsF);
    m.impl("row_params_bf", &b1RowParamsBf);
    m.impl("materialize_bf", &b1Materialize);
    m.impl("dense", &b1Dense);
}
