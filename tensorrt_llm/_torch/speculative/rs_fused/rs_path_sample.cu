/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The DFlash 2 drafter's ancestral path sampling for rejection sampling in one launch
 * (TRTLLM_DFLASH_PATH_SAMPLE_FUSED=1, path_sample.py).
 *
 * dflash2_sample_candidate_paths draws the block's K positions one after the other; every position is ~8 launches
 * (gather of the predecessor's score row, nan_to_num, the Philox offset add, the fused sampler on [B, top_k], clamp,
 * two indexed copies), 7 positions on the main stream of the drafter tail. Here one CTA per request walks the K
 * positions itself and runs, for each, the stock sampler body on its row:
 *
 *   row  = nan_to_num(edge_scores[b, s, predecessor, :], nan=0, posinf=0, neginf=0)
 *   (token, probs) = fusedSamplingBody<float, BLOCK, true, true> -- the copied header's statements, the block size
 *                    launchFusedSamplingSingleCta picks for B rows (1,024 up to 128 rows), the row's Philox stream
 *                    (seed[b], offset[b] + (slot0 + s) * span: _rng_state_per_request's per-request offsets)
 *   chosen[b, s] = clamp(token, 0, top_k - 1); proposal[b, s, :] = probs; predecessor = chosen[b, s]
 *
 * The body reads its row from a [B, top_k] buffer (blockIdx.x is the row), so each step's rows and offsets are
 * staged in per-step scratch slices: the same values the stock ops hand it. Built with probs.py's library flags.
 */
#include "fusedSamplingKernelsCommon.cuh"

#include <cstdint>
#include <cuda_runtime.h>

namespace tllm_rs_fused
{
namespace pathsample
{

using namespace tllm_rs_fused::fusedSampling;

template <int BLOCK>
__global__ void pathSampleKernel(float const* edgeScores, float const* temperatures, int32_t const* topKs,
    float const* topPs, float const* minPs, int64_t const* seeds, int64_t const* offsets, int64_t slot0, int64_t span,
    float* scratchRows, int64_t* scratchOffsets, int32_t* scratchTokens, float* scratchProbs, int64_t* chosen,
    float* proposal, int32_t numRows, int32_t numSteps, int32_t topK)
{
    __shared__ FusedSamplingShared<BLOCK> shared;
    __shared__ int64_t sPredecessor;
    int const b = blockIdx.x;
    int const tid = threadIdx.x;
    if (tid == 0)
    {
        sPredecessor = 0; // step 0 replicates the anchor across the predecessor axis: row 0
    }
    __syncthreads();
    for (int s = 0; s < numSteps; ++s)
    {
        int64_t const pred = sPredecessor;
        float* rows = scratchRows + static_cast<size_t>(s) * numRows * topK;
        int64_t* offs = scratchOffsets + static_cast<size_t>(s) * numRows;
        for (int j = tid; j < topK; j += blockDim.x)
        {
            float v = edgeScores[((static_cast<int64_t>(b) * numSteps + s) * topK + pred) * topK + j];
            v = (isnan(v) || isinf(v)) ? 0.0f : v;
            rows[static_cast<size_t>(b) * topK + j] = v;
        }
        if (tid == 0)
        {
            offs[b] = offsets[b] + (slot0 + s) * span;
        }
        __syncthreads();

        FusedSamplingParams p;
        p.logits = rows;
        p.temperatures = temperatures;
        p.topKs = topKs;
        p.topPs = topPs;
        p.minPs = minPs;
        p.seed = reinterpret_cast<uint64_t const*>(seeds);
        p.offset = reinterpret_cast<uint64_t const*>(offs);
        p.perRowRng = true;
        p.outputTokens = scratchTokens + static_cast<size_t>(s) * numRows;
        p.outputProbs = scratchProbs + static_cast<size_t>(s) * numRows * topK;
        p.numRows = numRows;
        p.vocabSize = topK;
        fusedSamplingBody<float, BLOCK, true, true>(p, shared);
        __syncthreads();

        if (tid == 0)
        {
            int64_t idx = static_cast<int64_t>(p.outputTokens[b]);
            idx = idx < 0 ? 0 : (idx > topK - 1 ? topK - 1 : idx);
            chosen[static_cast<int64_t>(b) * numSteps + s] = idx;
            sPredecessor = idx;
        }
        for (int j = tid; j < topK; j += blockDim.x)
        {
            proposal[(static_cast<int64_t>(b) * numSteps + s) * topK + j]
                = p.outputProbs[static_cast<size_t>(b) * topK + j];
        }
        __syncthreads();
    }
}

} // namespace pathsample
} // namespace tllm_rs_fused

//! C entry (ctypes). The stock sampler call on [B, top_k] rows uses its single-CTA family (numRows <= 32 calls
//! with a vocabulary of 65,536+ take the multi-CTA one; top_k rows never do); returns the cudaError_t.
extern "C" int rs_path_sample_launch(float const* edgeScores, float const* temperatures, int32_t const* topKs,
    float const* topPs, float const* minPs, int64_t const* seeds, int64_t const* offsets, int64_t slot0, int64_t span,
    float* scratchRows, int64_t* scratchOffsets, int32_t* scratchTokens, float* scratchProbs, int64_t* chosen,
    float* proposal, int32_t numRows, int32_t numSteps, int32_t topK, void* stream)
{
    using namespace tllm_rs_fused;
    using namespace tllm_rs_fused::pathsample;
    if (numRows <= 0 || numSteps <= 0)
    {
        return 0;
    }
    FusedSamplingParams probe;
    probe.outputProbs = scratchProbs;
    probe.numRows = numRows;
    probe.vocabSize = topK;
    if (fusedSampling::shouldUseMultiCta(probe))
    {
        return -1;
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (numRows <= fusedSampling::kWideBlockMaxRows)
    {
        pathSampleKernel<fusedSampling::kWideBlock><<<numRows, fusedSampling::kWideBlock, 0, s>>>(edgeScores,
            temperatures, topKs, topPs, minPs, seeds, offsets, slot0, span, scratchRows, scratchOffsets, scratchTokens,
            scratchProbs, chosen, proposal, numRows, numSteps, topK);
    }
    else
    {
        pathSampleKernel<fusedSampling::kNarrowBlock><<<numRows, fusedSampling::kNarrowBlock, 0, s>>>(edgeScores,
            temperatures, topKs, topPs, minPs, seeds, offsets, slot0, span, scratchRows, scratchOffsets, scratchTokens,
            scratchProbs, chosen, proposal, numRows, numSteps, topK);
    }
    return static_cast<int>(cudaGetLastError());
}
