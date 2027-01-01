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

#include "fusedSamplingKernelsCommon.cuh"
#include "tensorrt_llm/common/cudaUtils.h"

#include <type_traits>

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{
namespace fusedSampling
{

namespace
{

//! The vocabulary width the FIXED_VOCAB kernels are compiled for.
constexpr int kFixedVocab = kOneRequestVocabSize;
constexpr int kFixedSplit = kFixedVocab / kSmallBatchSplits;
static_assert(kFixedVocab % kSmallBatchSplits == 0);
//! Draft length of the single-request rows that use the FIXED_VOCAB kernels.
constexpr int kFixedDraftTokens = kOneRequestDraftTokens;

//! Several CTAs independently reduce contiguous vocabulary slices and leave their
//! online-softmax partials at the start of the output row.
template <typename T, bool FIXED_VOCAB = false>
__global__ void smallBatchSplitStatsKernel(FusedSamplingParams params)
{
    int const row = blockIdx.x / kSmallBatchSplits;
    int const split = blockIdx.x % kSmallBatchSplits;
    int const tid = threadIdx.x;
    RowParams const rp = loadRowParams(params, row);

    int const vocabSize = FIXED_VOCAB ? kFixedVocab : params.vocabSize;
    int const begin = static_cast<int>(static_cast<long long>(vocabSize) * split / kSmallBatchSplits);
    int const end = static_cast<int>(static_cast<long long>(vocabSize) * (split + 1) / kSmallBatchSplits);
    T const* rowLogits = static_cast<T const*>(params.logits) + static_cast<size_t>(row) * vocabSize;

    OnlineSoftmax local{-FLT_MAX, 0.0f, begin};
    if constexpr (FIXED_VOCAB)
    {
        // The strided loop below, unrolled: each thread folds the same columns in the same order.
#pragma unroll
        for (int j = 0; j < kFixedSplit; j += kSmallBatchSplitBlock)
        {
            if (j + tid < kFixedSplit)
            {
                int const i = begin + j + tid;
                float const value = toFloat(rowLogits[i]);
                // Limit load hoisting across the dependent softmax updates.
                asm volatile("" ::: "memory");
                local = combineOnlineSoftmax(local, OnlineSoftmax{__fmul_rn(value, rp.tempInv), 1.0f, i});
            }
        }
    }
    else
    {
        for (int i = begin + tid; i < end; i += blockDim.x)
        {
            local = combineOnlineSoftmax(local, OnlineSoftmax{__fmul_rn(toFloat(rowLogits[i]), rp.tempInv), 1.0f, i});
        }
    }

    using BlockReduceOnline = cub::BlockReduce<OnlineSoftmax, kSmallBatchSplitBlock>;
    __shared__ typename BlockReduceOnline::TempStorage temp;
    OnlineSoftmax const partial = BlockReduceOnline(temp).Reduce(local, OnlineSoftmaxOp());
    if (tid == 0)
    {
        float* rowProbs = params.outputProbs + static_cast<size_t>(row) * vocabSize;
        reinterpret_cast<OnlineSoftmax*>(rowProbs)[split] = partial;
    }
}

//! Reuse the split-vocabulary grid to write neutral probabilities or build pure-top-p's
//! first radix histogram. Other filters leave their merged statistics for the final CTA.
template <typename T, bool NEED_TOKENS>
__global__ void smallBatchSplitOutputKernel(FusedSamplingParams params)
{
    int const row = blockIdx.x / kSmallBatchSplits;
    int const split = blockIdx.x % kSmallBatchSplits;
    int const tid = threadIdx.x;
    int const vocabSize = params.vocabSize;
    RowParams const rp = loadRowParams(params, row);

    T const* rowLogits = static_cast<T const*>(params.logits) + static_cast<size_t>(row) * vocabSize;
    float* rowProbs = params.outputProbs + static_cast<size_t>(row) * vocabSize;
    int const splitBegin = static_cast<int>(static_cast<long long>(vocabSize) * split / kSmallBatchSplits);
    int const splitEnd = static_cast<int>(static_cast<long long>(vocabSize) * (split + 1) / kSmallBatchSplits);
    __shared__ OnlineSoftmax sRowStats;
    if (tid == 0)
    {
        OnlineSoftmax rowStats = reinterpret_cast<OnlineSoftmax const*>(rowProbs)[0];
        for (int other = 1; other < kSmallBatchSplits; ++other)
        {
            rowStats = combineOnlineSoftmax(rowStats, reinterpret_cast<OnlineSoftmax const*>(rowProbs)[other]);
        }
        sRowStats = rowStats;
        if (split == 0)
        {
            *reinterpret_cast<OnlineSoftmax*>(rowProbs + kMergedStatsOffset) = rowStats;
        }
    }
    __syncthreads();
    OnlineSoftmax const rowStats = sRowStats;
    // The finalize CTA of a greedy row needs only the merged statistics written above.
    if (rp.greedy || rp.needTopK || rp.needMinP)
    {
        return;
    }

    // The first radix pass is dominated by contended shared atomics. Spread it across
    // the same slice grid as the online-softmax pass, then leave one folded histogram per
    // slice in the output buffer for the row CTA to merge and continue descending.
    __shared__ int sCount[kRadixBuckets * kHistCopies];
    __shared__ float sMass[kRadixBuckets * kHistCopies];
    if (rp.needTopP)
    {
        for (int b = tid; b < kRadixBuckets * kHistCopies; b += blockDim.x)
        {
            sCount[b] = 0;
            sMass[b] = 0.0f;
        }
        __syncthreads();

        int const copy = (tid >> 5) & (kHistCopies - 1);
        int* const myCount = sCount + copy * kRadixBuckets;
        float* const myMass = sMass + copy * kRadixBuckets;
        for (int i = splitBegin + tid; i < splitEnd; i += blockDim.x)
        {
            float const w = weightOf(rowLogits, i, rp.tempInv, rowStats.max);
            uint32_t const digit = __float_as_uint(w) >> (32 - kRadixBits);
            atomicAdd(&myCount[digit], 1);
            atomicAdd(&myMass[digit], w);
        }
        __syncthreads();

        float* const splitHistogram = rowProbs + kSplitHistogramOffset + split * kSplitHistogramStride;
        for (int b = tid; b < kRadixBuckets; b += blockDim.x)
        {
            int totalCount = sCount[b];
            float totalMass = sMass[b];
#pragma unroll
            for (int c = 1; c < kHistCopies; ++c)
            {
                totalCount += sCount[c * kRadixBuckets + b];
                totalMass += sMass[c * kRadixBuckets + b];
            }
            reinterpret_cast<int*>(splitHistogram)[b] = totalCount;
            splitHistogram[kRadixBuckets + b] = totalMass;
        }
        return;
    }

    float const scale = 1.0f / rowStats.sum;
    int const begin = splitBegin > kSmallBatchWorkspaceFloats ? splitBegin : kSmallBatchWorkspaceFloats;

    bool const probsAligned = (reinterpret_cast<uintptr_t>(rowProbs) % kVecBytes) == 0;
    int const vecBegin = probsAligned ? (begin + 3) / 4 : 0;
    int const vecEnd = probsAligned ? splitEnd / 4 : 0;
    float localProbMass = 0.0f;
    int const prologueEnd = vecBegin * 4 < splitEnd ? vecBegin * 4 : splitEnd;
    for (int i = begin + tid; i < prologueEnd; i += blockDim.x)
    {
        float const p = weightOf(rowLogits, i, rp.tempInv, rowStats.max) * scale;
        rowProbs[i] = p;
        if constexpr (NEED_TOKENS)
        {
            localProbMass += p;
        }
    }
    for (int v = vecBegin + tid; v < vecEnd; v += blockDim.x)
    {
        float4 out;
        float* elems = reinterpret_cast<float*>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            elems[j] = weightOf(rowLogits, v * 4 + j, rp.tempInv, rowStats.max) * scale;
            if constexpr (NEED_TOKENS)
            {
                localProbMass += elems[j];
            }
        }
        reinterpret_cast<float4*>(rowProbs)[v] = out;
    }
    // The tail picks up wherever the prologue and the vectorized loop stopped, but never
    // below begin: an unaligned row leaves vecBegin == vecEnd == prologueEnd == 0, and a
    // tail starting there would overwrite the scratch header the finalize CTA still has to
    // read. Taking prologueEnd into account as well keeps a slice narrower than one float4
    // (vecBegin > vecEnd) from re-walking indices the prologue already covered and
    // double-counting localProbMass; the static assert on kSmallBatchSplitMinVocab makes
    // that unreachable today, but the tail should not depend on it.
    int const covered = vecEnd * 4 > prologueEnd ? vecEnd * 4 : prologueEnd;
    int const tailBegin = covered > begin ? covered : begin;
    for (int i = tailBegin + tid; i < splitEnd; i += blockDim.x)
    {
        float const p = weightOf(rowLogits, i, rp.tempInv, rowStats.max) * scale;
        rowProbs[i] = p;
        if constexpr (NEED_TOKENS)
        {
            localProbMass += p;
        }
    }

    if constexpr (NEED_TOKENS)
    {
        using BlockReduceF = cub::BlockReduce<float, kSmallBatchSplitBlock>;
        __shared__ typename BlockReduceF::TempStorage temp;
        float const splitMass = BlockReduceF(temp).Sum(localProbMass);
        if (tid == 0)
        {
            rowProbs[kSplitMassOffset + split] = splitMass;
        }
    }
}

//! Finish split-owned rows, or continue the normal fused body from the precomputed
//! statistics. Mixing both in one grid keeps heterogeneous rows concurrent.
template <typename T, bool NEED_TOKENS, bool FIXED_VOCAB = false>
__global__ void smallBatchSplitFinalizeKernel(FusedSamplingParams params)
{
    int const row = blockIdx.x;
    int const tid = threadIdx.x;
    int const vocabSize = params.vocabSize;
    RowParams const rp = loadRowParams(params, row);
    __shared__ FusedSamplingShared<kWideBlock> shared;
    float* const rowProbs = params.outputProbs + static_cast<size_t>(row) * vocabSize;
    if (rp.greedy)
    {
        // The row's scratch header holds the merged statistics: read the argmax before the one-hot
        // overwrites it.
        if (tid == 0)
        {
            shared.argmax = reinterpret_cast<OnlineSoftmax const*>(rowProbs + kMergedStatsOffset)->argmax;
        }
        __syncthreads();
        writeGreedyRow<NEED_TOKENS, true>(params, row, shared.argmax, rowProbs);
        return;
    }
    if (rp.needTopK || rp.needMinP)
    {
        fusedSamplingBody<T, kWideBlock, NEED_TOKENS, true, true>(params, shared);
        return;
    }

    T const* rowLogits = static_cast<T const*>(params.logits) + static_cast<size_t>(row) * vocabSize;
    using BlockReduceF = cub::BlockReduce<float, kWideBlock>;
    using BlockScanF = cub::BlockScan<float, kWideBlock>;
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
    float& sTarget = shared.target;
    int& sArgMax = shared.argmax;
    int& sToken = shared.token;

    if (tid == 0)
    {
        OnlineSoftmax const rowStats = *reinterpret_cast<OnlineSoftmax const*>(rowProbs + kMergedStatsOffset);
        sMaxScaled = rowStats.max;
        sTotalMass = rowStats.sum;
        sArgMax = rowStats.argmax;
        if constexpr (NEED_TOKENS)
        {
            if (!rp.needTopP)
            {
                for (int split = 0; split < kSmallBatchSplits; ++split)
                {
                    sMass[split] = rowProbs[kSplitMassOffset + split];
                }
            }
        }
    }
    __syncthreads();
    float const maxScaled = sMaxScaled;
    float const totalMass = sTotalMass;
    int const argmax = sArgMax;

    if (rp.needTopP)
    {
        // Merge the per-slice first-pass histograms into the layout findThreshold expects:
        // copy 0 is scanned in place, while copy 1 preserves each bucket's raw count.
        for (int b = tid; b < kRadixBuckets; b += blockDim.x)
        {
            int totalCount = 0;
            float totalMass = 0.0f;
#pragma unroll
            for (int split = 0; split < kSmallBatchSplits; ++split)
            {
                float const* splitHistogram = rowProbs + kSplitHistogramOffset + split * kSplitHistogramStride;
                totalCount += reinterpret_cast<int const*>(splitHistogram)[b];
                totalMass += splitHistogram[kRadixBuckets + b];
            }
            sCount[b] = totalCount;
            sCount[kRadixBuckets + b] = totalCount;
            sMass[b] = totalMass;
            sMass[kRadixBuckets + b] = totalMass;
        }
        __syncthreads();

        float threshold = findThreshold<T>(rowLogits, vocabSize, rp.tempInv, maxScaled, 0.0f, 0, rp.topP * totalMass,
            /*byCount=*/false, sCount, sMass, sCand, &sCandCount, &sBucketCount, &sChosen, &sCountHi, &sMassHi, &sFired,
            /*firstHistogramReady=*/true);

        float localKept = 0.0f;
        forEachLogit(rowLogits, vocabSize,
            [&](int, float logit)
            {
                float const w = __expf(__fmul_rn(logit, rp.tempInv) - maxScaled);
                if (w >= threshold)
                {
                    localKept += w;
                }
            });
        float const blockKept = BlockReduceF(temp.reduceF).Sum(localKept);
        if (tid == 0)
        {
            sKeptMass = blockKept;
        }
        __syncthreads();

        float keptMass = sKeptMass;
        if (!(keptMass > 0.0f))
        {
            threshold = 0.0f;
            keptMass = totalMass;
            localKept = 0.0f;
            forEachLogit(rowLogits, vocabSize,
                [&](int, float logit) { localKept += __expf(__fmul_rn(logit, rp.tempInv) - maxScaled); });
        }

        float const outputScale = 1.0f / keptMass;
        int const probVecCount = vocabSize / 4;
        bool const probsAligned = (reinterpret_cast<uintptr_t>(rowProbs) % kVecBytes) == 0;
        if (probsAligned)
        {
            for (int v = tid; v < probVecCount; v += blockDim.x)
            {
                float4 out;
                float* elems = reinterpret_cast<float*>(&out);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    float const w = weightOf(rowLogits, v * 4 + j, rp.tempInv, maxScaled);
                    elems[j] = w >= threshold ? w * outputScale : 0.0f;
                }
                reinterpret_cast<float4*>(rowProbs)[v] = out;
            }
            for (int i = probVecCount * 4 + tid; i < vocabSize; i += blockDim.x)
            {
                float const w = weightOf(rowLogits, i, rp.tempInv, maxScaled);
                rowProbs[i] = w >= threshold ? w * outputScale : 0.0f;
            }
        }
        else
        {
            for (int i = tid; i < vocabSize; i += blockDim.x)
            {
                float const w = weightOf(rowLogits, i, rp.tempInv, maxScaled);
                rowProbs[i] = w >= threshold ? w * outputScale : 0.0f;
            }
        }

        if constexpr (NEED_TOKENS)
        {
            if (tid == 0)
            {
                curandStatePhilox4_32_10_t state;
                initRowRng(params, row, &state);
                sTarget = curand_uniform(&state) * keptMass;
                sToken = -1;
            }
            __syncthreads();

            float base = 0.0f;
            BlockScanF(temp.scanF).ExclusiveSum(localKept, base);
            __syncthreads();
            if (sTarget >= base && sTarget < base + localKept)
            {
                float running = base;
                bool found = false;
                forEachLogit(rowLogits, vocabSize,
                    [&](int i, float logit)
                    {
                        if (found)
                        {
                            return;
                        }
                        float const w = __expf(__fmul_rn(logit, rp.tempInv) - maxScaled);
                        if (w < threshold)
                        {
                            return;
                        }
                        running += w;
                        if (running > sTarget)
                        {
                            sToken = i;
                            found = true;
                        }
                    });
            }
            __syncthreads();
            if (tid == 0)
            {
                params.outputTokens[row] = sToken >= 0 ? sToken : argmax;
            }
        }
        return;
    }

    float const scale = 1.0f / totalMass;
    if constexpr (NEED_TOKENS)
    {
        if constexpr (FIXED_VOCAB)
        {
            // Threads stage the header in the unused candidate buffer; thread zero still sums it in order.
            static_assert(kSmallBatchWorkspaceFloats <= kWideBlock && kSmallBatchWorkspaceFloats <= kCandCap);
            if (tid < kSmallBatchWorkspaceFloats)
            {
                float const p = weightOf(rowLogits, tid, rp.tempInv, maxScaled) * scale;
                rowProbs[tid] = p;
                sCand[tid] = p;
            }
            __syncthreads();
        }
        if (tid == 0)
        {
            float headMass = 0.0f;
            for (int i = 0; i < kSmallBatchWorkspaceFloats; ++i)
            {
                if constexpr (FIXED_VOCAB)
                {
                    headMass += sCand[i];
                }
                else
                {
                    float const p = weightOf(rowLogits, i, rp.tempInv, maxScaled) * scale;
                    rowProbs[i] = p;
                    headMass += p;
                }
            }
            sMass[0] += headMass;

            float totalProbMass = 0.0f;
            for (int split = 0; split < kSmallBatchSplits; ++split)
            {
                totalProbMass += sMass[split];
            }
            curandStatePhilox4_32_10_t state;
            initRowRng(params, row, &state);
            float const target = curand_uniform(&state) * totalProbMass;

            float massBefore = 0.0f;
            sChosen = kSmallBatchSplits - 1;
            for (int split = 0; split < kSmallBatchSplits; ++split)
            {
                if (target < massBefore + sMass[split])
                {
                    sChosen = split;
                    break;
                }
                massBefore += sMass[split];
            }
            sTarget = target - massBefore;
            sToken = -1;
        }
    }
    else
    {
        for (int i = tid; i < kSmallBatchWorkspaceFloats; i += blockDim.x)
        {
            rowProbs[i] = weightOf(rowLogits, i, rp.tempInv, maxScaled) * scale;
        }
    }

    if constexpr (NEED_TOKENS)
    {
        __syncthreads();
        int const chosenSplit = sChosen;
        int const splitBegin = static_cast<int>(static_cast<long long>(vocabSize) * chosenSplit / kSmallBatchSplits);
        int const splitEnd
            = static_cast<int>(static_cast<long long>(vocabSize) * (chosenSplit + 1) / kSmallBatchSplits);
        // A fixed split width keeps each thread's probabilities in registers for the scan and the walk.
        constexpr int kTerms = (kFixedSplit + kWideBlock - 1) / kWideBlock;
        float terms[kTerms];
        float localProbMass = 0.0f;
        if constexpr (FIXED_VOCAB)
        {
#pragma unroll
            for (int j = 0; j < kTerms; ++j)
            {
                int const col = tid + j * kWideBlock;
                if (col < kFixedSplit)
                {
                    terms[j] = rowProbs[splitBegin + col];
                }
            }
#pragma unroll
            for (int j = 0; j < kTerms; ++j)
            {
                if (tid + j * kWideBlock < kFixedSplit)
                {
                    localProbMass += terms[j];
                }
            }
        }
        else
        {
            for (int i = splitBegin + tid; i < splitEnd; i += blockDim.x)
            {
                localProbMass += rowProbs[i];
            }
        }
        float base = 0.0f;
        float splitTotal = 0.0f;
        BlockScanF(temp.scanF).ExclusiveSum(localProbMass, base, splitTotal);
        __syncthreads();

        // sTarget was carved out of sMass[chosenSplit] -- a float4 tree reduction over
        // kSmallBatchSplitBlock threads plus a serial head sum -- while this scan re-sums
        // the same range with a kWideBlock scalar stride. Those are structurally different
        // reduction trees, so they disagree by more than the ulp-level rounding the argmax
        // fallback is calibrated for; a residual past the re-summed total would leave every
        // interval test below false and silently demote the row to argmax.
        float const target = fminf(sTarget, nextafterf(splitTotal, -FLT_MAX));
        if (target >= base && target < base + localProbMass)
        {
            float running = base;
            bool found = false;
            if constexpr (FIXED_VOCAB)
            {
#pragma unroll
                for (int j = 0; j < kTerms; ++j)
                {
                    int const col = tid + j * kWideBlock;
                    if (!found && col < kFixedSplit)
                    {
                        running += terms[j];
                        if (running > target)
                        {
                            sToken = splitBegin + col;
                            found = true;
                        }
                    }
                }
            }
            else
            {
                for (int i = splitBegin + tid; i < splitEnd; i += blockDim.x)
                {
                    if (found)
                    {
                        continue;
                    }
                    running += rowProbs[i];
                    if (running > target)
                    {
                        sToken = i;
                        found = true;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0)
        {
            params.outputTokens[row] = sToken >= 0 ? sToken : argmax;
        }
    }
}

//! Whether the call is one request's verification rows (BF16, probabilities only) or draft rows (FP32, with
//! tokens) over kFixedVocab on SM103.
template <typename T>
bool usesFixedVocab(FusedSamplingParams const& params)
{
    bool const verify
        = std::is_same_v<T, __nv_bfloat16> && params.numRows == kFixedDraftTokens + 1 && params.outputTokens == nullptr;
    bool const draft
        = std::is_same_v<T, float> && params.numRows == kFixedDraftTokens && params.outputTokens != nullptr;
    return (verify || draft) && params.vocabSize == kFixedVocab && common::getSMVersion() == 103;
}

template <typename T, bool FIXED_VOCAB>
void launchSplitKernels(FusedSamplingParams const& params, cudaStream_t stream)
{
    dim3 const statsGrid(params.numRows * kSmallBatchSplits);
    dim3 const statsBlock(kSmallBatchSplitBlock);
    smallBatchSplitStatsKernel<T, FIXED_VOCAB><<<statsGrid, statsBlock, 0, stream>>>(params);

    dim3 const rowGrid(params.numRows);
    dim3 const finishBlock(kWideBlock);
    if (params.outputTokens != nullptr)
    {
        smallBatchSplitOutputKernel<T, true><<<statsGrid, statsBlock, 0, stream>>>(params);
        // Only FP32 draft rows sample tokens over the fixed vocabulary (usesFixedVocab).
        smallBatchSplitFinalizeKernel<T, true, FIXED_VOCAB && std::is_same_v<T, float>>
            <<<rowGrid, finishBlock, 0, stream>>>(params);
    }
    else
    {
        smallBatchSplitOutputKernel<T, false><<<statsGrid, statsBlock, 0, stream>>>(params);
        smallBatchSplitFinalizeKernel<T, false><<<rowGrid, finishBlock, 0, stream>>>(params);
    }
}

} // namespace

template <typename T>
void launchFusedSamplingMultiCta(FusedSamplingParams const& params, cudaStream_t stream)
{
    // Only FP32 draft rows and BF16 verification rows have fixed-vocabulary kernels.
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, __nv_bfloat16>)
    {
        if (usesFixedVocab<T>(params))
        {
            launchSplitKernels<T, true>(params, stream);
            sync_check_cuda_error(stream);
            return;
        }
    }
    launchSplitKernels<T, false>(params, stream);
    sync_check_cuda_error(stream);
}

template void launchFusedSamplingMultiCta<float>(FusedSamplingParams const&, cudaStream_t);
template void launchFusedSamplingMultiCta<__half>(FusedSamplingParams const&, cudaStream_t);
template void launchFusedSamplingMultiCta<__nv_bfloat16>(FusedSamplingParams const&, cudaStream_t);

} // namespace fusedSampling
} // namespace kernels

TRTLLM_NAMESPACE_END
