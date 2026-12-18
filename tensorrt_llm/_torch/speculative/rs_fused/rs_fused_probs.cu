/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The rejection path's target distribution in one launch (TRTLLM_RS_FUSED_PROBS=1, probs.py).
 *
 * Bit for bit what the served chain writes in three launches:
 *   _zero_masked_rows_kernel   (interface.py: the CUDA-graph padding requests' logits rows set to 0, in place)
 *   fusedSamplingKernel<float, BLOCK, false, true>  (torch.ops.trtllm.fused_compute_probs_from_logits)
 *   _rs_sanitize_kernel        (rs_guard: a row with a non-finite value or no positive mass becomes a point mass on
 *                               the position's draft token; row_bad flags)
 *
 * The probability body is fusedSamplingBody's NEED_PROBS && !NEED_TOKENS path of the copied header
 * (fusedSamplingKernelsCommon.cuh, verbatim apart from the namespace). Rows cut by top-k alone (the served
 * defaults: generation_config top_k 64, top_p 1, min_p 0) take a fast path; every other row runs the stock passes.
 *
 * The stock kernel reads the row five times on such a row (pass 1 softmax stats; the radix descent's pass-0
 * histogram and its gather; pass 4 kept mass; pass 5 output), each sweep bound by the SFU (one __expf per element)
 * at the kernel's occupancy. The fast path reads it twice, and on most rows once:
 *
 *  1. pass 1, the stock statements (thread t combines exactly its elements, in forEachLogit's order; the loads
 *     are issued ahead, which changes no operand), and beside them each thread's 4 largest scaled logits: V, a
 *     16-bit-prefix floor of the k-th largest of those 4 x BLOCK distinct elements (two radix passes in shared
 *     memory), has at least k elements of the row at or above it.
 *  2. one sweep keeps the elements with s = l * (1/T) >= V - ln(16) - 0.05 (the survivors): w = __expf(s - max)
 *     appended to the shared candidate buffer and, in traversal order, to the thread's own list. The sweep is
 *     skipped when no thread's 4th largest reaches that bound: an element a thread did not keep is at most its 4th
 *     largest, so every thread's survivors are then among its kept values (appended in column order, which is
 *     its traversal order, with the same w): the same buffer contents and the same lists.
 *  Why the survivors are all the descent and passes 4 / 5 need: k elements have s >= V, so w >= w(V) up to
 *  __expf's rounding, and the descent's pass-0 bucket (top 8 bits of w: one bucket spans a factor 4) is at most
 *  one below w(V)'s; any element in that bucket or above has w >= w(V) / 16, i.e. s > V - ln(16) - 0.05 (the
 *  0.05 covers __expf's relative error); the kept set (w >= threshold) lies in that bucket or above. Elements below the
 * bucket only enter the stock histogram's counts of lower buckets, which decide nothing: the descent takes the largest
 *  bucket whose count from the top reaches k, and every later pass histograms only the chosen range.
 *  3. the descent's four passes run on the candidate buffer with the stock statements (counts are integers);
 *  4. pass 4 adds the w >= threshold of each thread's list in list order (the stock thread's additions: the
 *     elements its sweep skips are below the threshold), then the stock block Sum;
 *  5. pass 5 writes each thread's float4 chunks from its list (zeros elsewhere): the same w * scale.
 * Taken only when it is exact by construction: finite stats (a NaN or inf logit makes the stock sum or max
 * non-finite), k <= BLOCK, w(V) a normal float far from underflow (the bucket argument), aligned rows, at most
 * kCandCap survivors and kListCap per thread; otherwise the stock passes 3-5.
 *
 * The sanitizer's criteria are evaluated on the values stored (probabilities are never negative, so "sum <= 0" is
 * "no positive value"); a bad row is rewritten after a block barrier, as _rs_sanitize_kernel rewrites it.
 * Built by probs.py with the library's own nvcc flags (-O3, no fast math); host entry with a C ABI.
 */
#include "fusedSamplingKernelsCommon.cuh"

#include <climits>
#include <cstdint>
#include <cuda_runtime.h>

namespace tllm_rs_fused
{
namespace rsfused
{

using namespace tllm_rs_fused::fusedSampling;

//! Per-thread list capacity of the fast path (survivors one thread visits; ~ survivors / BLOCK on average).
constexpr int kListCap = 16;
//! The survivor margin below V in scaled-logit units: ln(16) -- two radix buckets of w (one bucket spans a factor
//! 4), so that a w(V) sitting on a bucket floor cannot move the descent's bucket below the survivors -- + 0.05 for
//! __expf's approximation (relative error ~1e-6: no monotonicity of the SFU is assumed).
constexpr float kSkipMargin = 2.7725887f + 0.05f;
//! w(V) at or above this keeps every bucket in the argument normal (no flush-to-zero, no underflow).
constexpr float kSkipMinWeight = 0x1p-100f;
//! Loads in flight per thread in the row sweeps.
constexpr int kSweepLoads = 4;

struct ThreadList
{
    int n;
    bool overflow;
    int idx[kListCap];
    float w[kListCap];
};

__device__ inline void listPush(ThreadList& list, int i, float w)
{
    if (list.n < kListCap)
    {
        list.idx[list.n] = i;
        list.w[list.n] = w;
        ++list.n;
    }
    else
    {
        list.overflow = true;
    }
}

//! forEachLogit with U vector loads in flight per thread: every thread calls ``fn`` on exactly its forEachLogit
//! elements in exactly forEachLogit's order (v = tid, tid + blockDim, ...; a vector's elements in index order;
//! then the scalar tail), so every per-thread accumulation is the stock one; only the loads are issued ahead.
template <int U, typename T, typename Fn>
__device__ inline void forEachLogitU(T const* row, int vocabSize, Fn fn)
{
    constexpr int kWidth = kVecBytes / sizeof(T);
    if ((reinterpret_cast<uintptr_t>(row) % kVecBytes) != 0)
    {
        for (int i = threadIdx.x; i < vocabSize; i += blockDim.x)
        {
            fn(i, toFloat(row[i]));
        }
        return;
    }
    int const vecCount = vocabSize / kWidth;
    int const stride = blockDim.x;
    int v = threadIdx.x;
    for (; v + (U - 1) * stride < vecCount; v += U * stride)
    {
        int4 packed[U];
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            packed[u] = reinterpret_cast<int4 const*>(row)[v + u * stride];
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            T const* elems = reinterpret_cast<T const*>(&packed[u]);
#pragma unroll
            for (int j = 0; j < kWidth; ++j)
            {
                fn((v + u * stride) * kWidth + j, toFloat(elems[j]));
            }
        }
    }
    for (; v < vecCount; v += stride)
    {
        int4 const packed = reinterpret_cast<int4 const*>(row)[v];
        T const* elems = reinterpret_cast<T const*>(&packed);
#pragma unroll
        for (int j = 0; j < kWidth; ++j)
        {
            fn(v * kWidth + j, toFloat(elems[j]));
        }
    }
    for (int i = vecCount * kWidth + threadIdx.x; i < vocabSize; i += blockDim.x)
    {
        fn(i, toFloat(row[i]));
    }
}

struct FMaxOp
{
    __device__ inline float operator()(float a, float b) const
    {
        return fmaxf(a, b);
    }
};

__device__ inline uint32_t orderKey(float x)
{
    uint32_t const b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ inline float fromOrderKey(uint32_t k)
{
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

//! Scaled-logit maxima each thread keeps in pass 1 (its own top kTopPerThread, distinct elements).
constexpr int kTopPerThread = 4;

//! A value V with at least k of the block's ``x`` (kTopPerThread per thread) at or above it: the floor of the
//! 16-bit key prefix of their k-th largest (two 8-bit radix passes). ``hist`` >= kRadixBuckets ints. Uniform.
__device__ float blockKthFloor(float const (&x)[kTopPerThread], int k, int* hist, int* sChosen, long long* sCountHi)
{
    int const tid = threadIdx.x;
    uint32_t key[kTopPerThread];
#pragma unroll
    for (int j = 0; j < kTopPerThread; ++j)
    {
        key[j] = orderKey(x[j]);
    }
    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    long long countHi = 0;
    for (int pass = 0; pass < 2; ++pass)
    {
        int const shift = 24 - 8 * pass;
        for (int b = tid; b < kRadixBuckets; b += blockDim.x)
        {
            hist[b] = 0;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kTopPerThread; ++j)
        {
            if ((key[j] & mask) == prefix)
            {
                atomicAdd(&hist[(key[j] >> shift) & (kRadixBuckets - 1)], 1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int offset = 1; offset < kRadixBuckets; offset <<= 1)
        {
            int add = 0;
            bool const active = tid < kRadixBuckets && tid + offset < kRadixBuckets;
            if (active)
            {
                add = hist[tid + offset];
            }
            __syncthreads();
            if (active)
            {
                hist[tid] += add;
            }
            __syncthreads();
        }
        if (tid == 0)
        {
            *sChosen = 0;
        }
        __syncthreads();
        if (tid < kRadixBuckets && countHi + hist[tid] >= k)
        {
            atomicMax(sChosen, tid);
        }
        __syncthreads();
        int const chosen = *sChosen;
        if (tid == 0)
        {
            *sCountHi = countHi + (chosen + 1 < kRadixBuckets ? hist[chosen + 1] : 0);
        }
        __syncthreads();
        countHi = *sCountHi;
        prefix |= static_cast<uint32_t>(chosen) << shift;
        mask |= static_cast<uint32_t>(kRadixBuckets - 1) << shift;
        __syncthreads();
    }
    return fromOrderKey(prefix);
}

//! findThreshold's four byCount passes (the copied header's statements, its useShared branch) on the candidate
//! buffer ``sCand[0, *sCandCount)``, which holds every element the descent can count at or above its chosen range.
__device__ float findThresholdOnCandidates(long long targetCount, int* sCount, float* sCand, int* sCandCount,
    int* sBucketCount, int* sChosen, long long* sCountHi, bool* sFired)
{
    uint32_t prefix = 0u;
    uint32_t fixedMask = 0u;
    long long countHi = 0;
    int const tid = threadIdx.x;
    int const n = *sCandCount;
    for (int pass = 0; pass < kRadixPasses; ++pass)
    {
        int const shift = 32 - kRadixBits * (pass + 1);
        if (tid == 0)
        {
            *sFired = false;
        }
        for (int b = tid; b < kRadixBuckets * kHistCopies; b += blockDim.x)
        {
            sCount[b] = 0;
        }
        __syncthreads();
        int const copy = (tid >> 5) & (kHistCopies - 1);
        int* const myCount = sCount + copy * kRadixBuckets;
        for (int i = tid; i < n; i += blockDim.x)
        {
            uint32_t const bits = __float_as_uint(sCand[i]);
            if ((bits & fixedMask) != prefix)
            {
                continue;
            }
            atomicAdd(&myCount[(bits >> shift) & (kRadixBuckets - 1)], 1);
        }
        __syncthreads();
        for (int b = tid; b < kRadixBuckets; b += blockDim.x)
        {
            int totalCount = sCount[b];
#pragma unroll
            for (int c = 1; c < kHistCopies; ++c)
            {
                totalCount += sCount[c * kRadixBuckets + b];
            }
            sCount[b] = totalCount;
            sCount[kRadixBuckets + b] = totalCount;
        }
        __syncthreads();
#pragma unroll
        for (int offset = 1; offset < kRadixBuckets; offset <<= 1)
        {
            int addCount = 0;
            bool const active = tid < kRadixBuckets && tid + offset < kRadixBuckets;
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
        if (tid < kRadixBuckets && countHi + sCount[tid] >= targetCount)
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
            *sCountHi = countHi + (b + 1 < kRadixBuckets ? sCount[b + 1] : 0);
            *sBucketCount = sCount[kRadixBuckets + b];
        }
        __syncthreads();
        if (pass == 0 && !*sFired)
        {
            return 0.0f;
        }
        prefix |= static_cast<uint32_t>(*sChosen) << shift;
        fixedMask |= static_cast<uint32_t>(kRadixBuckets - 1) << shift;
        countHi = *sCountHi;
        __syncthreads();
    }
    return __uint_as_float(prefix);
}

//! What the fused launch adds to FusedSamplingParams.
struct RsExtra
{
    //! [numRows] nonzero = the row is a CUDA-graph padding request's (zero its logits first), or nullptr.
    uint8_t const* padRows{nullptr};
    //! Sanitizer (nullptr row_bad: off).
    int8_t* rowBad{nullptr};
    int32_t const* draftTokens{nullptr};
    int64_t draftStride{0};
    int32_t numDrafts{0};
    //! [3] diagnostic counters (rows that took the fast path, rows in all, fast-path rows read once), or nullptr.
    int32_t* stats{nullptr};
};

template <typename T, int BLOCK>
__device__ void rsFusedProbsBody(
    FusedSamplingParams const& params, RsExtra const& ex, FusedSamplingShared<BLOCK>& shared)
{
    int const row = blockIdx.x;
    int const tid = threadIdx.x;
    int const vocabSize = params.vocabSize;
    T const* rowLogits = static_cast<T const*>(params.logits) + static_cast<size_t>(row) * vocabSize;
    float* rowProbs = params.outputProbs + static_cast<size_t>(row) * vocabSize;

    // _zero_masked_rows_kernel: a padding request's logits row is zeroed in place before anything reads it.
    if (ex.padRows != nullptr && ex.padRows[row] != 0)
    {
        T* w = const_cast<T*>(rowLogits);
        for (int i = tid; i < vocabSize; i += blockDim.x)
        {
            w[i] = static_cast<T>(0.0f);
        }
        __syncthreads();
    }

    RowParams const rp = loadRowParams(params, row);

    using BlockReduceF = cub::BlockReduce<float, BLOCK>;
    using BlockReduceOnline = cub::BlockReduce<OnlineSoftmax, BLOCK>;

    auto& temp = shared.temp;
    int* const sCount = shared.count;
    float* const sMass = shared.mass;
    float* const sCand = shared.cand;
    int& sCandCount = shared.candCount;
    int& sBucketCount = shared.bucketCount;
    int& sChosen = shared.chosen;
    long long& sCountHi = shared.countHi;
    float& sMassHi = shared.massHi;
    bool& sFired = shared.fired;
    float& sMaxScaled = shared.maxScaled;
    float& sTotalMass = shared.totalMass;
    float& sKeptMass = shared.keptMass;
    float& sSurvivingMass = shared.survivingMass;
    int& sArgMax = shared.argmax;

    bool const vecRows = (reinterpret_cast<uintptr_t>(rowLogits) % kVecBytes) == 0
        && (reinterpret_cast<uintptr_t>(rowProbs) % kVecBytes) == 0 && sizeof(T) == sizeof(float);
    bool const topKOnly = rp.needTopK && !rp.needTopP && !rp.needMinP;
    bool const padRow = ex.padRows != nullptr && ex.padRows[row] != 0;

    float threshold = rp.needMinP ? rp.minP : 0.0f;
    float maxScaled = 0.0f;
    ThreadList list;
    list.n = 0;
    list.overflow = false;
    // 0: the stock passes; 1: the survivor fast path; 2: a zeroed (padding) row under top-k alone.
    int path = 0;
    // Path 1 with the survivors taken from sweep A's kept values (no second read of the row).
    bool keptSurvivors = false;

    if (topKOnly && padRow && vecRows)
    {
        // Every logit is 0: s = 0 * (1/T) = 0, max 0, w = __expf(0) = 1 for every element; the descent keeps every
        // element (all w = 1 >= its threshold 1.0, k < vocab); the stock pass 4 adds ones (exact integers) per
        // thread and block-reduces them (exact): keptMass = vocab; pass 5 writes 1 * (1 / vocab) everywhere.
        path = 2;
    }
    else if (topKOnly && rp.topK <= BLOCK * kTopPerThread && vecRows)
    {
        // --- Sweep A (no SFU work): the max, each thread's 4 largest scaled logits (and their columns), any
        // non-finite one.
        float tmax = -FLT_MAX;
        bool nonFiniteIn = false;
        float top[kTopPerThread];
        int topIdx[kTopPerThread];
#pragma unroll
        for (int j = 0; j < kTopPerThread; ++j)
        {
            top[j] = __int_as_float(0xff800000);
            topIdx[j] = -1;
        }
        forEachLogitU<kSweepLoads * 2>(rowLogits, vocabSize,
            [&](int i, float logit)
            {
                float v = __fmul_rn(logit, rp.tempInv);
                nonFiniteIn = nonFiniteIn || !isfinite(v);
                tmax = fmaxf(tmax, v);
                if (v > top[kTopPerThread - 1])
                {
                    int vi = i;
#pragma unroll
                    for (int j = 0; j < kTopPerThread; ++j)
                    {
                        if (v > top[j])
                        {
                            float const t = top[j];
                            int const ti = topIdx[j];
                            top[j] = v;
                            topIdx[j] = vi;
                            v = t;
                            vi = ti;
                        }
                    }
                }
            });
        // The stock max (the online combine keeps the larger max: the maximum of a finite row; only the sign of a
        // zero maximum can differ, which changes no s - max).
        float const blockMax = BlockReduceF(temp.reduceF).Reduce(tmax, FMaxOp());
        if (tid == 0)
        {
            sMaxScaled = blockMax;
        }
        bool const anyNonFinite = __syncthreads_or(nonFiniteIn) != 0;
        maxScaled = sMaxScaled;
        if (!anyNonFinite)
        {
            float const floorV = blockKthFloor(top, rp.topK, sCount, &sChosen, &sCountHi);
            float const wV = __expf(floorV - maxScaled);
            uint32_t const d = __float_as_uint(wV) >> 24;
            if (isfinite(floorV) && wV >= kSkipMinWeight && d >= 2)
            {
                // The descent's pass-0 bucket is >= d (every element at or above V has w >= wV up to __expf's
                // rounding), or d - 1 when wV sits within that rounding of its bucket's floor.
                uint32_t const dLow = (wV * (1.0f - 0x1p-16f) >= __uint_as_float(d << 24)) ? d : d - 1;
                // floor(dLow) = 2^((dLow << 1) - 127): survivors are every element whose w can reach it.
                float const sSkip
                    = maxScaled + static_cast<float>(static_cast<int>(dLow << 1) - 127) * 0.6931471805599453f - 0.05f;
                if (tid == 0)
                {
                    sCandCount = 0;
                }
                // A thread whose 4th largest is below sSkip kept every survivor it visited (every element it did not
                // keep is at most its 4th largest). Only when some thread's 4th largest reaches sSkip can a survivor
                // be missing from the kept values, and only then is the row read again.
                keptSurvivors = __syncthreads_or(top[kTopPerThread - 1] >= sSkip) == 0;
                if (keptSurvivors)
                {
                    // The survivors are a prefix of the thread's kept values (sorted by value); append them in
                    // column order -- the sweep's traversal order -- with the sweep's w.
                    int sIdx[kTopPerThread - 1];
                    float sVal[kTopPerThread - 1];
#pragma unroll
                    for (int j = 0; j < kTopPerThread - 1; ++j)
                    {
                        bool const survivor = top[j] >= sSkip;
                        sIdx[j] = survivor ? topIdx[j] : INT_MAX;
                        sVal[j] = top[j];
                    }
                    auto order = [&](int a, int b)
                    {
                        if (sIdx[a] > sIdx[b])
                        {
                            int const ti = sIdx[a];
                            float const tv = sVal[a];
                            sIdx[a] = sIdx[b];
                            sVal[a] = sVal[b];
                            sIdx[b] = ti;
                            sVal[b] = tv;
                        }
                    };
                    static_assert(kTopPerThread - 1 == 3, "the column-order network below sorts three entries");
                    order(0, 1);
                    order(1, 2);
                    order(0, 1);
#pragma unroll
                    for (int j = 0; j < kTopPerThread - 1; ++j)
                    {
                        if (sIdx[j] != INT_MAX)
                        {
                            float const w = __expf(sVal[j] - maxScaled);
                            int const slot = atomicAdd(&sCandCount, 1);
                            if (slot < kCandCap)
                            {
                                sCand[slot] = w;
                            }
                            listPush(list, sIdx[j], w);
                        }
                    }
                }
                else
                {
                    // --- Sweep B: the survivors (rare) get their w, in the buffer and in the thread's list.
                    forEachLogitU<kSweepLoads * 2>(rowLogits, vocabSize,
                        [&](int i, float logit)
                        {
                            float const sv = __fmul_rn(logit, rp.tempInv);
                            if (sv >= sSkip)
                            {
                                float const w = __expf(sv - maxScaled);
                                int const slot = atomicAdd(&sCandCount, 1);
                                if (slot < kCandCap)
                                {
                                    sCand[slot] = w;
                                }
                                listPush(list, i, w);
                            }
                        });
                }
                __syncthreads();
                bool const fits = sCandCount <= kCandCap;
                if (__syncthreads_and(fits && !list.overflow) != 0)
                {
                    float const topKThreshold = findThresholdOnCandidates(static_cast<long long>(rp.topK), sCount,
                        sCand, &sCandCount, &sBucketCount, &sChosen, &sCountHi, &sFired);
                    if (topKThreshold > 0.0f)
                    {
                        threshold = topKThreshold;
                        path = 1;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (path == 0)
    {
        // --- Pass 1 (the stock NEED_PROBS branch): max, total mass and argmax in one read.
        OnlineSoftmax local{-FLT_MAX, 0.0f, 0};
        forEachLogitU<kSweepLoads>(rowLogits, vocabSize,
            [&](int i, float logit) {
                local = combineOnlineSoftmax(local, OnlineSoftmax{__fmul_rn(logit, rp.tempInv), 1.0f, i});
            });
        OnlineSoftmax const rowStats = BlockReduceOnline(temp.reduceOnline).Reduce(local, OnlineSoftmaxOp());
        if (tid == 0)
        {
            sMaxScaled = rowStats.max;
            sArgMax = rowStats.argmax;
            sTotalMass = rowStats.sum;
        }
        __syncthreads();
        maxScaled = sMaxScaled;

        // --- Pass 2: min-p's re-total.
        if (rp.needMinP)
        {
            float localMass = 0.0f;
            forEachLogitU<kSweepLoads>(rowLogits, vocabSize,
                [&](int, float logit)
                {
                    float const w = __expf(__fmul_rn(logit, rp.tempInv) - maxScaled);
                    if (w >= rp.minP)
                    {
                        localMass += w;
                    }
                });
            float const filteredMass = BlockReduceF(temp.reduceF).Sum(localMass);
            if (tid == 0)
            {
                sTotalMass = filteredMass;
            }
            __syncthreads();
        }

        // --- Pass 3: rank / mass thresholds.
        if (rp.needTopK)
        {
            float const topKThreshold = findThreshold<T>(rowLogits, vocabSize, rp.tempInv, maxScaled, threshold,
                static_cast<long long>(rp.topK), 0.0f, /*byCount=*/true, sCount, sMass, sCand, &sCandCount,
                &sBucketCount, &sChosen, &sCountHi, &sMassHi, &sFired);
            threshold = fmaxf(threshold, topKThreshold);
        }
        if (rp.needTopP)
        {
            if (threshold > 0.0f)
            {
                float localSurviving = 0.0f;
                forEachLogitU<kSweepLoads>(rowLogits, vocabSize,
                    [&](int, float logit)
                    {
                        float const w = __expf(__fmul_rn(logit, rp.tempInv) - maxScaled);
                        if (w >= threshold)
                        {
                            localSurviving += w;
                        }
                    });
                float const survivingMass = BlockReduceF(temp.reduceF).Sum(localSurviving);
                if (tid == 0)
                {
                    sSurvivingMass = survivingMass;
                }
            }
            else if (tid == 0)
            {
                sSurvivingMass = sTotalMass;
            }
            __syncthreads();

            float const topPThreshold = findThreshold<T>(rowLogits, vocabSize, rp.tempInv, maxScaled, threshold, 0,
                rp.topP * sSurvivingMass, /*byCount=*/false, sCount, sMass, sCand, &sCandCount, &sBucketCount, &sChosen,
                &sCountHi, &sMassHi, &sFired);
            threshold = fmaxf(threshold, topPThreshold);
        }
    }
    bool const fast = path == 1;

    // --- Pass 4: kept mass.
    float keptMass = sTotalMass;
    if (path == 2)
    {
        threshold = 1.0f;
        keptMass = static_cast<float>(vocabSize);
    }
    else if (threshold > 0.0f)
    {
        float localKept = 0.0f;
        if (fast)
        {
            for (int e = 0; e < list.n; ++e)
            {
                float const w = list.w[e];
                if (w >= threshold)
                {
                    localKept += w;
                }
            }
        }
        else
        {
            forEachLogitU<kSweepLoads>(rowLogits, vocabSize,
                [&](int, float logit)
                {
                    float const w = __expf(__fmul_rn(logit, rp.tempInv) - maxScaled);
                    if (w >= threshold)
                    {
                        localKept += w;
                    }
                });
        }
        float const blockKept = BlockReduceF(temp.reduceF).Sum(localKept);
        if (tid == 0)
        {
            sKeptMass = blockKept;
        }
        __syncthreads();
        keptMass = sKeptMass;
    }
    if (ex.stats != nullptr && tid == 0)
    {
        atomicAdd(&ex.stats[0], path != 0 ? 1 : 0);
        atomicAdd(&ex.stats[1], 1);
        atomicAdd(&ex.stats[2], path == 1 && keptSurvivors ? 1 : 0);
    }
    bool fastOut = fast;
    if (!(keptMass > 0.0f))
    {
        keptMass = sTotalMass;
        threshold = 0.0f;
        fastOut = false;
    }

    // --- Pass 5: the renormalized distribution (and the sanitizer's criteria on the stored values).
    float const scale = 1.0f / keptMass;
    int const probVecCount = vocabSize / 4;
    bool const probsAligned = (reinterpret_cast<uintptr_t>(rowProbs) % kVecBytes) == 0;
    bool nonFinite = false;
    bool anyPositive = false;
    auto note = [&](float v)
    {
        nonFinite = nonFinite || !isfinite(v);
        anyPositive = anyPositive || v > 0.0f;
    };
    if (path == 2)
    {
        float const p = 1.0f * scale;
        float4 const out = make_float4(p, p, p, p);
        for (int v = tid; v < probVecCount; v += blockDim.x)
        {
            reinterpret_cast<float4*>(rowProbs)[v] = out;
        }
        for (int i = probVecCount * 4 + tid; i < vocabSize; i += blockDim.x)
        {
            rowProbs[i] = p;
        }
        note(p);
    }
    else if (fastOut)
    {
        int e = 0;
        for (int v = tid; v < probVecCount; v += blockDim.x)
        {
            float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float* outElems = reinterpret_cast<float*>(&out);
            while (e < list.n && list.idx[e] < (v + 1) * 4)
            {
                float const w = list.w[e];
                float const p = w >= threshold ? w * scale : 0.0f;
                outElems[list.idx[e] - v * 4] = p;
                note(p);
                ++e;
            }
            reinterpret_cast<float4*>(rowProbs)[v] = out;
        }
        for (int i = probVecCount * 4 + tid; i < vocabSize; i += blockDim.x)
        {
            float p = 0.0f;
            if (e < list.n && list.idx[e] == i)
            {
                float const w = list.w[e];
                p = w >= threshold ? w * scale : 0.0f;
                ++e;
            }
            rowProbs[i] = p;
            note(p);
        }
    }
    else if (probsAligned && vecRows)
    {
        // The stock loop's values (weightOf is __expf(__fmul_rn(logit, tempInv) - maxScaled) of the same logits),
        // with the logits read as aligned vectors, kSweepLoads per thread in flight.
        int v = tid;
        int const stride = blockDim.x;
        auto emit = [&](int vv, float4 const in)
        {
            float4 out;
            float const* inElems = reinterpret_cast<float const*>(&in);
            float* outElems = reinterpret_cast<float*>(&out);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                float const w = __expf(__fmul_rn(inElems[j], rp.tempInv) - maxScaled);
                outElems[j] = w >= threshold ? w * scale : 0.0f;
                note(outElems[j]);
            }
            reinterpret_cast<float4*>(rowProbs)[vv] = out;
        };
        float4 const* src = reinterpret_cast<float4 const*>(rowLogits);
        for (; v + (kSweepLoads - 1) * stride < probVecCount; v += kSweepLoads * stride)
        {
            float4 in[kSweepLoads];
#pragma unroll
            for (int u = 0; u < kSweepLoads; ++u)
            {
                in[u] = src[v + u * stride];
            }
#pragma unroll
            for (int u = 0; u < kSweepLoads; ++u)
            {
                emit(v + u * stride, in[u]);
            }
        }
        for (; v < probVecCount; v += stride)
        {
            emit(v, src[v]);
        }
        for (int i = probVecCount * 4 + tid; i < vocabSize; i += blockDim.x)
        {
            float const w = weightOf(rowLogits, i, rp.tempInv, maxScaled);
            rowProbs[i] = w >= threshold ? w * scale : 0.0f;
            note(rowProbs[i]);
        }
    }
    else if (probsAligned)
    {
        for (int v = tid; v < probVecCount; v += blockDim.x)
        {
            float4 out;
            float* outElems = reinterpret_cast<float*>(&out);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                float const w = weightOf(rowLogits, v * 4 + j, rp.tempInv, maxScaled);
                outElems[j] = w >= threshold ? w * scale : 0.0f;
                note(outElems[j]);
            }
            reinterpret_cast<float4*>(rowProbs)[v] = out;
        }
        for (int i = probVecCount * 4 + tid; i < vocabSize; i += blockDim.x)
        {
            float const w = weightOf(rowLogits, i, rp.tempInv, maxScaled);
            rowProbs[i] = w >= threshold ? w * scale : 0.0f;
            note(rowProbs[i]);
        }
    }
    else
    {
        for (int i = tid; i < vocabSize; i += blockDim.x)
        {
            float const w = weightOf(rowLogits, i, rp.tempInv, maxScaled);
            rowProbs[i] = w >= threshold ? w * scale : 0.0f;
            note(rowProbs[i]);
        }
    }

    // --- The sanitizer (_rs_sanitize_kernel): flag, and only a flagged row is rewritten.
    if (ex.rowBad != nullptr)
    {
        bool const anyNonFinite = __syncthreads_or(nonFinite) != 0;
        bool const anyPos = __syncthreads_or(anyPositive) != 0;
        bool const bad = anyNonFinite || !anyPos;
        if (tid == 0)
        {
            ex.rowBad[row] = bad ? 1 : 0;
        }
        if (bad)
        {
            int const K = ex.numDrafts;
            int const g = row / (K + 1);
            int const pos = row - g * (K + 1);
            int64_t tok = static_cast<int64_t>(ex.draftTokens[g * ex.draftStride + min(pos, K - 1)]);
            tok = (tok >= 0 && tok < vocabSize) ? tok : 0;
            for (int i = tid; i < vocabSize; i += blockDim.x)
            {
                rowProbs[i] = i == tok ? 1.0f : 0.0f;
            }
        }
    }
}

template <typename T, int BLOCK>
__global__ void rsFusedProbsKernel(FusedSamplingParams params, RsExtra ex)
{
    __shared__ FusedSamplingShared<BLOCK> shared;
    rsFusedProbsBody<T, BLOCK>(params, ex, shared);
}

} // namespace rsfused
} // namespace tllm_rs_fused

//! C entry (ctypes). Returns the cudaError_t of the launch. Rows <= kSmallBatchSplitMaxRows (the stock op's
//! multi-CTA family) are refused (-1): the caller keeps the stock op for them.
extern "C" int rs_fused_probs_launch(void const* logits, float const* temperatures, int32_t const* topKs,
    float const* topPs, float const* minPs, float* outProbs, int32_t numRows, int32_t vocabSize, uint8_t const* padRows,
    int8_t* rowBad, int32_t const* draftTokens, int64_t draftStride, int32_t numDrafts, int32_t* stats, void* stream)
{
    using namespace tllm_rs_fused;
    using namespace tllm_rs_fused::rsfused;
    FusedSamplingParams params;
    params.logits = logits;
    params.temperatures = temperatures;
    params.topKs = topKs;
    params.topPs = topPs;
    params.minPs = minPs;
    params.numRows = numRows;
    params.vocabSize = vocabSize;
    params.outputProbs = outProbs;
    if (numRows <= 0)
    {
        return 0;
    }
    if (fusedSampling::shouldUseMultiCta(params))
    {
        return -1;
    }
    RsExtra ex;
    ex.padRows = padRows;
    ex.rowBad = rowBad;
    ex.draftTokens = draftTokens;
    ex.draftStride = draftStride;
    ex.numDrafts = numDrafts;
    ex.stats = stats;
    dim3 const grid(numRows);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    // launchFusedSamplingSingleCta's block rule.
    if (numRows <= fusedSampling::kWideBlockMaxRows)
    {
        rsFusedProbsKernel<float, fusedSampling::kWideBlock><<<grid, fusedSampling::kWideBlock, 0, s>>>(params, ex);
    }
    else
    {
        rsFusedProbsKernel<float, fusedSampling::kNarrowBlock><<<grid, fusedSampling::kNarrowBlock, 0, s>>>(params, ex);
    }
    return static_cast<int>(cudaGetLastError());
}
