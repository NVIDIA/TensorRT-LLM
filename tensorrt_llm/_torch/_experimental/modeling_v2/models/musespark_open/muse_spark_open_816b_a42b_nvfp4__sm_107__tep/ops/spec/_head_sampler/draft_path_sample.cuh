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

// The DFlash 2 sampled path walk (ops/spec/draft_path_sample.py), one CTA per request.
//
// The built-in sampled walk (dflash2_sample_candidate_paths with DFlashWorker's
// sample_step) runs, per draft position t: a gather of the row edge_scores[b, t, pred, :]
// (unary + bilinear), nan_to_num, the rows' Philox offsets, and
// fusedSamplingKernel<float, BLOCK, true, true> over the [B, top_k] rows (one CTA of BLOCK
// threads per row: 1024 up to kWideBlockMaxRows rows, else 512), then the clamp of the
// drawn index, which is the next position's predecessor. Afterwards it gathers the drawn
// candidates' vocabulary ids and scatters each position's distribution into the
// slot-indexed draft_probs rows.
//
// Here one CTA of the same BLOCK threads per request runs every position: it writes the
// position's row (the same single FP32 add, then nan_to_num) and the rows' offsets to
// scratch laid out as the built-in's tensors, calls the shipped kernel body on them with
// the same parameters, and keeps the drawn index for the next position. Row b of the body
// is blockIdx.x == b in both, so the body reads, reduces, draws and writes exactly what
// the shipped kernel does for that row.

#pragma once

#include "fusedSamplingKernelsCommon.cuh"

namespace tensorrt_llm
{
namespace kernels
{
namespace fusedSampling
{

struct DraftPathSampleParams
{
    //! [B, K, top_k, top_k] FP32 bilinear scores (no unary term), contiguous.
    float const* edges{nullptr};
    //! [B, K, top_k] FP32 unary logits, contiguous.
    float const* unary{nullptr};
    //! [B, K, top_k] int64 vocabulary ids, contiguous.
    int64_t const* ids{nullptr};
    //! [>= B] per-request sampling parameters, as the built-in passes them.
    float const* temperatures{nullptr};
    int32_t const* topKs{nullptr};
    float const* topPs{nullptr};
    float const* minPs{nullptr};
    //! [B] per-request Philox seed and offset-window base.
    int64_t const* seed{nullptr};
    int64_t const* offset{nullptr};
    //! The window slot of draft position 0 and the slot span: position t draws at
    //! offset + (slotBase + t) * slotSpan.
    int64_t slotBase{0};
    int64_t slotSpan{0};
    //! Scratch, position-major as the built-in's per-position tensors: [K, B, top_k] rows
    //! and probabilities, [K, B] offsets and drawn indices.
    float* rows{nullptr};
    float* probs{nullptr};
    int64_t* offsets{nullptr};
    int32_t* picks{nullptr};
    //! [B, K] int32 draft tokens.
    int32_t* tokens{nullptr};
    //! Optional slot-indexed draft distributions [slots, >= K, >= vocab] and [B] slot ids.
    float* draftProbs{nullptr};
    int64_t const* slots{nullptr};
    int64_t draftProbsSlotStride{0};
    int64_t draftProbsStepStride{0};
    int32_t numRows{0};
    int32_t numSteps{0};
    int32_t topK{0};
    //! Lattice form only (draftPathLatticeKernel / draftPathWalkKernel): every (position, predecessor) row's
    //! scratch, [K, top_k, B, top_k] rows and probabilities, [K, top_k, B] offsets and drawn indices.
    float* latRows{nullptr};
    float* latProbs{nullptr};
    int64_t* latOffsets{nullptr};
    int32_t* latPicks{nullptr};
    //! Optional (lattice form, draftPathWalkKernel): rs_fast's compact-q records, [slots, >= K, top_k] int32 candidate ids
    //! and FP32 distributions at [cqSlots[b], t] and the [slots] int32 valid word of cqSlots[b] set to 1 -- the three
    //! writes rs_fast's draft method issues after this op (ids.to(int32), the distributions, index_fill 1).
    int32_t* cqIds{nullptr};
    float* cqP{nullptr};
    int32_t* cqValid{nullptr};
    int64_t const* cqSlots{nullptr};
    int64_t cqSlotStride{0};
    int64_t cqStepStride{0};
};

template <int BLOCK>
__global__ void draftPathSampleKernel(DraftPathSampleParams p)
{
    __shared__ FusedSamplingShared<BLOCK> shared;
    __shared__ int sPredecessor;
    int const b = blockIdx.x;
    int const tid = threadIdx.x;
    int const topK = p.topK;
    if (tid == 0)
    {
        // Position 0 replicates the anchor across the predecessor axis; the built-in reads row 0.
        sPredecessor = 0;
    }
    __syncthreads();
    for (int t = 0; t < p.numSteps; ++t)
    {
        int const predecessor = sPredecessor;
        size_t const cell = static_cast<size_t>(b) * p.numSteps + t;
        size_t const stepRows = static_cast<size_t>(t) * p.numRows;
        float* const rows = p.rows + stepRows * topK;
        if (tid < topK)
        {
            float score = p.unary[cell * topK + tid] + p.edges[(cell * topK + predecessor) * topK + tid];
            // nan_to_num(nan=0, posinf=0, neginf=0).
            if (isnan(score) || isinf(score))
            {
                score = 0.0f;
            }
            rows[static_cast<size_t>(b) * topK + tid] = score;
        }
        if (tid == 0)
        {
            p.offsets[stepRows + b] = p.offset[b] + (p.slotBase + t) * p.slotSpan;
        }
        __syncthreads();

        FusedSamplingParams fs;
        fs.logits = rows;
        fs.temperatures = p.temperatures;
        fs.topKs = p.topKs;
        fs.topPs = p.topPs;
        fs.minPs = p.minPs;
        fs.seed = reinterpret_cast<uint64_t const*>(p.seed);
        fs.offset = reinterpret_cast<uint64_t const*>(p.offsets + stepRows);
        // The built-in passes one seed and offset per row.
        fs.perRowRng = true;
        fs.outputTokens = p.picks + stepRows;
        fs.outputProbs = p.probs + stepRows * topK;
        fs.numRows = p.numRows;
        fs.vocabSize = topK;
        fusedSamplingBody<float, BLOCK, true, true>(fs, shared);
        __syncthreads();

        int index = p.picks[stepRows + b];
        // A degenerate row may yield an out-of-range draw; the built-in clamps before its gather.
        index = index < 0 ? 0 : (index > topK - 1 ? topK - 1 : index);
        if (tid == 0)
        {
            sPredecessor = index;
            p.tokens[cell] = static_cast<int32_t>(p.ids[cell * topK + index]);
        }
        if (p.draftProbs != nullptr && tid < topK)
        {
            float* const dst = p.draftProbs + p.slots[b] * p.draftProbsSlotStride + t * p.draftProbsStepStride;
            dst[p.ids[cell * topK + tid]] = p.probs[(stepRows + b) * topK + tid];
        }
        __syncthreads();
    }
}

//! The shipped walk (draftPathSampleKernel<BLOCK>'s statements) on all BLOCK threads of the CTA.
template <int BLOCK>
__device__ __forceinline__ void shippedWalk(
    DraftPathSampleParams const& p, FusedSamplingShared<BLOCK>& shared, int& sPredecessor)
{
    int const b = blockIdx.x;
    int const tid = threadIdx.x;
    int const topK = p.topK;
    if (tid == 0)
    {
        sPredecessor = 0;
    }
    __syncthreads();
    for (int t = 0; t < p.numSteps; ++t)
    {
        int const predecessor = sPredecessor;
        size_t const cell = static_cast<size_t>(b) * p.numSteps + t;
        size_t const stepRows = static_cast<size_t>(t) * p.numRows;
        float* const rows = p.rows + stepRows * topK;
        if (tid < topK)
        {
            float score = p.unary[cell * topK + tid] + p.edges[(cell * topK + predecessor) * topK + tid];
            if (isnan(score) || isinf(score))
            {
                score = 0.0f;
            }
            rows[static_cast<size_t>(b) * topK + tid] = score;
        }
        if (tid == 0)
        {
            p.offsets[stepRows + b] = p.offset[b] + (p.slotBase + t) * p.slotSpan;
        }
        __syncthreads();

        FusedSamplingParams fs;
        fs.logits = rows;
        fs.temperatures = p.temperatures;
        fs.topKs = p.topKs;
        fs.topPs = p.topPs;
        fs.minPs = p.minPs;
        fs.seed = reinterpret_cast<uint64_t const*>(p.seed);
        fs.offset = reinterpret_cast<uint64_t const*>(p.offsets + stepRows);
        fs.perRowRng = true;
        fs.outputTokens = p.picks + stepRows;
        fs.outputProbs = p.probs + stepRows * topK;
        fs.numRows = p.numRows;
        fs.vocabSize = topK;
        fusedSamplingBody<float, BLOCK, true, true>(fs, shared);
        __syncthreads();

        int index = p.picks[stepRows + b];
        index = index < 0 ? 0 : (index > topK - 1 ? topK - 1 : index);
        if (tid == 0)
        {
            sPredecessor = index;
            p.tokens[cell] = static_cast<int32_t>(p.ids[cell * topK + index]);
        }
        if (p.draftProbs != nullptr && tid < topK)
        {
            float* const dst = p.draftProbs + p.slots[b] * p.draftProbsSlotStride + t * p.draftProbsStepStride;
            dst[p.ids[cell * topK + tid]] = p.probs[(stepRows + b) * topK + tid];
        }
        __syncthreads();
    }
}

//! The walk with one warp per request on neutral rows (no top-k below top_k, no top-p, no min-p),
//! launched with BLOCK threads per request (block argument 32 of the op).
//!
//! On such a row the shipped body runs pass 1 (online softmax, a block reduce), pass 5 (the
//! renormalized distribution, whose per-thread mass seeds the scan) and pass 6 (an exclusive block
//! scan, the draw and one thread's re-walk); every other pass is skipped. With the row's 16-byte
//! vectors on threads 0..top_k/4 - 1 (top_k a multiple of 4, at most 128 vectors, aligned scratch),
//! those threads all sit in warp 0 and in the first raking segment of the block scan, and the other
//! threads hold the identities, so the block's results are:
//!   - pass 1: warp 0's shuffle reduce of the per-thread online-softmax partials (cub::WarpReduce,
//!     the reduction BlockReduce's WARP_REDUCTIONS runs on warp 0; the other warps' aggregates are
//!     identities, which the combine passes through unchanged);
//!   - pass 6: the exclusive prefix of thread v = the left-to-right sum of threads 0..v-1's masses
//!     (the raking upsweep and downsweep add the segment's values in order; the zeros of the other
//!     threads do not change a sum).
//! This kernel computes exactly those on warp 0 with the same per-thread traversal and the same
//! intrinsics (__fmul_rn, __expf, the IEEE reciprocal of the shipped build), so it writes the same
//! rows, offsets, probabilities, draws, tokens and draft_probs. A row with any filter active, or a
//! shape outside the conditions above, runs the shipped body with all BLOCK threads (BLOCK >= 256:
//! the threshold search's 256 buckets need 256 threads), as draftPathSampleKernel<BLOCK> does.
//! The request's unary logits and bilinear scores are staged once in shared memory (the shipped
//! body's histogram storage, unused on a neutral row) before warp 0 starts its dependent chain.
template <int BLOCK>
__global__ void draftPathSampleWarpKernel(DraftPathSampleParams p)
{
    static_assert(BLOCK >= kRadixBuckets, "the fallback body needs a thread per radix bucket");
    __shared__ FusedSamplingShared<BLOCK> shared;
    __shared__ int sPredecessor;
    int const b = blockIdx.x;
    int const tid = threadIdx.x;
    int const topK = p.topK;
    int const nVec = topK / 4;

    FusedSamplingParams rowView;
    rowView.temperatures = p.temperatures;
    rowView.topKs = p.topKs;
    rowView.topPs = p.topPs;
    rowView.minPs = p.minPs;
    rowView.vocabSize = topK;
    RowParams const rp = loadRowParams(rowView, b);
    bool const neutral = !rp.needTopK && !rp.needTopP && !rp.needMinP;
    size_t const edgeSpan = static_cast<size_t>(p.numSteps) * topK * topK;
    size_t const unarySpan = static_cast<size_t>(p.numSteps) * topK;
    bool const shape = (topK % 4) == 0 && nVec <= 32 && (reinterpret_cast<uintptr_t>(p.rows) % kVecBytes) == 0
        && (reinterpret_cast<uintptr_t>(p.probs) % kVecBytes) == 0 && edgeSpan <= kRadixBuckets * kHistCopies
        && unarySpan <= kCandCap;

    if (!(neutral && shape))
    {
        shippedWalk<BLOCK>(p, shared, sPredecessor);
        return;
    }

    // Neutral row: stage this request's scores (the same FP32 values) while every thread is here.
    float* const sEdges = shared.mass;
    float* const sUnary = shared.cand;
    {
        size_t const cell0 = static_cast<size_t>(b) * p.numSteps;
        float const* const gEdges = p.edges + cell0 * topK * topK;
        float const* const gUnary = p.unary + cell0 * topK;
        for (size_t i = tid; i < edgeSpan; i += BLOCK)
        {
            sEdges[i] = gEdges[i];
        }
        for (size_t i = tid; i < unarySpan; i += BLOCK)
        {
            sUnary[i] = gUnary[i];
        }
    }
    __syncthreads();
    if (tid >= 32)
    {
        return;
    }
    int const lane = tid;
    float const tempInv = rp.tempInv;
    using WarpReduceOnline = cub::WarpReduce<OnlineSoftmax>;
    __shared__ typename WarpReduceOnline::TempStorage warpTemp;

    int predecessor = 0;
    for (int t = 0; t < p.numSteps; ++t)
    {
        size_t const cell = static_cast<size_t>(b) * p.numSteps + t;
        size_t const stepRows = static_cast<size_t>(t) * p.numRows;
        float* const rowLogits = p.rows + (stepRows + b) * topK;
        float* const rowProbs = p.probs + (stepRows + b) * topK;
        float const* const u = sUnary + static_cast<size_t>(t) * topK;
        float const* const e = sEdges + (static_cast<size_t>(t) * topK + predecessor) * topK;

        // The row (one FP32 add, nan_to_num), held by its pass-1 thread: vector `lane` = elements 4 lane .. 4 lane + 3.
        float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        OnlineSoftmax local{-FLT_MAX, 0.0f, 0};
        if (lane < nVec)
        {
            float4 out;
            float* const o = reinterpret_cast<float*>(&out);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                int const i = 4 * lane + j;
                float score = u[i] + e[i];
                if (isnan(score) || isinf(score))
                {
                    score = 0.0f;
                }
                x[j] = score;
                o[j] = score;
                local = combineOnlineSoftmax(local, OnlineSoftmax{__fmul_rn(score, tempInv), 1.0f, i});
            }
            reinterpret_cast<float4*>(rowLogits)[lane] = out;
        }
        int64_t const rowOffset = p.offset[b] + (p.slotBase + t) * p.slotSpan;
        if (lane == 0)
        {
            p.offsets[stepRows + b] = rowOffset;
        }

        // Pass 1.
        OnlineSoftmax const agg = WarpReduceOnline(warpTemp).Reduce(local, OnlineSoftmaxOp());
        float const maxScaled = __shfl_sync(0xffffffffu, agg.max, 0);
        float const totalMass = __shfl_sync(0xffffffffu, agg.sum, 0);
        int const argmax = __shfl_sync(0xffffffffu, agg.argmax, 0);
        __syncwarp();

        // No filter: threshold 0, kept mass = total mass.
        float const threshold = 0.0f;
        float const keptMass = totalMass;

        // Pass 5 (its per-thread kept mass seeds the scan: aligned float row and probabilities).
        float const scale = 1.0f / keptMass;
        float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float localKept = 0.0f;
        if (lane < nVec)
        {
            float4 out;
            float* const o = reinterpret_cast<float*>(&out);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                w[j] = __expf(__fmul_rn(x[j], tempInv) - maxScaled);
                o[j] = w[j] >= threshold ? w[j] * scale : 0.0f;
                if (w[j] >= threshold)
                {
                    localKept += w[j];
                }
            }
            reinterpret_cast<float4*>(rowProbs)[lane] = out;
        }

        // Pass 6: draw, exclusive prefix (left to right over threads 0..lane-1), re-walk.
        float target = 0.0f;
        if (lane == 0)
        {
            FusedSamplingParams rng;
            rng.seed = reinterpret_cast<uint64_t const*>(p.seed);
            rng.offset = reinterpret_cast<uint64_t const*>(p.offsets + stepRows);
            rng.perRowRng = true;
            curandStatePhilox4_32_10_t state;
            initRowRng(rng, b, &state);
            target = curand_uniform(&state) * keptMass;
        }
        target = __shfl_sync(0xffffffffu, target, 0);
        float base = 0.0f;
        for (int v = 0; v < nVec; ++v)
        {
            float const m = __shfl_sync(0xffffffffu, localKept, v);
            if (v < lane)
            {
                base += m;
            }
        }
        int token = -1;
        if (lane < nVec && target >= base && target < base + localKept)
        {
            float running = base;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                if (token < 0 && !(w[j] < threshold))
                {
                    running += w[j];
                    if (running > target)
                    {
                        token = 4 * lane + j;
                    }
                }
            }
        }
        unsigned const hit = __ballot_sync(0xffffffffu, token >= 0);
        int pick = argmax;
        if (hit != 0u)
        {
            // Spans are disjoint, so at most one lane draws (the shipped body stores that lane's index).
            pick = __shfl_sync(0xffffffffu, token, __ffs(hit) - 1);
        }
        if (lane == 0)
        {
            p.picks[stepRows + b] = pick;
        }

        int const index = pick < 0 ? 0 : (pick > topK - 1 ? topK - 1 : pick);
        predecessor = index;
        if (lane == 0)
        {
            p.tokens[cell] = static_cast<int32_t>(p.ids[cell * topK + index]);
        }
        if (p.draftProbs != nullptr)
        {
            // The lanes' vector stores above, read back per element (as the shipped body's scatter does).
            __syncwarp();
            float* const dst = p.draftProbs + p.slots[b] * p.draftProbsSlotStride + t * p.draftProbsStepStride;
            for (int i = lane; i < topK; i += 32)
            {
                dst[p.ids[cell * topK + i]] = rowProbs[i];
            }
        }
        __syncwarp();
    }
}

//! The walk from a table of every (position, predecessor) row (block argument 16 of the op).
//!
//! A position's row depends on the walk only through its predecessor, and its Philox draw not at all
//! (the offset is the position's window slot). On a neutral row (see draftPathSampleWarpKernel) this
//! kernel therefore evaluates all numSteps x topK candidate rows at once -- each on a group of G lanes
//! (G = topK / 4 rounded up to a power of two), the row's vector v on lane v of its group, with the
//! group reduce in the shuffle order cub's warp reduce uses on warp 0 (offsets 1, 2, .. G / 2, then
//! only identities): pass 1's (max, mass, argmax), pass 5's weights and probabilities and each lane's
//! kept mass and left-to-right prefix -- and the numSteps uniforms on their own threads; one thread then
//! walks the table (the shipped re-walk on the stored weights), and the CTA writes the visited rows'
//! scores, offsets, probabilities, draws, tokens and draft_probs. Every value is computed by the same
//! statements as in draftPathSampleWarpKernel, so the writes are the shipped block's bit for bit. A row
//! with any filter, or a shape whose table does not fit the body's unused shared memory, runs the
//! shipped body on all BLOCK threads.
template <int BLOCK>
__global__ void draftPathSampleTableKernel(DraftPathSampleParams p)
{
    static_assert(BLOCK >= kRadixBuckets && BLOCK % 32 == 0, "the fallback body needs a thread per radix bucket");
    __shared__ FusedSamplingShared<BLOCK> shared;
    __shared__ int sPredecessor;
    __shared__ int sPath[64];
    __shared__ int sPick[64];
    __shared__ float sUniform[64];
    int const b = blockIdx.x;
    int const tid = threadIdx.x;
    int const topK = p.topK;
    int const steps = p.numSteps;
    int const nVec = topK / 4;
    int group = 1;
    while (group < nVec)
    {
        group <<= 1;
    }

    FusedSamplingParams rowView;
    rowView.temperatures = p.temperatures;
    rowView.topKs = p.topKs;
    rowView.topPs = p.topPs;
    rowView.minPs = p.minPs;
    rowView.vocabSize = topK;
    RowParams const rp = loadRowParams(rowView, b);
    bool const neutral = !rp.needTopK && !rp.needTopP && !rp.needMinP;
    int const cands = steps * topK;
    size_t const edgeSpan = static_cast<size_t>(cands) * topK;
    // Table layout: mass area = [edges | weights], count area = [probs | prefix | kept | total | argmax],
    // cand area = [unary].
    bool const shape = (topK % 4) == 0 && group <= 32 && steps <= 64
        && (reinterpret_cast<uintptr_t>(p.rows) % kVecBytes) == 0
        && (reinterpret_cast<uintptr_t>(p.probs) % kVecBytes) == 0 && 2 * edgeSpan <= kRadixBuckets * kHistCopies
        && edgeSpan + 2 * static_cast<size_t>(cands) * nVec + 2 * static_cast<size_t>(cands)
            <= kRadixBuckets * kHistCopies
        && static_cast<size_t>(cands) <= kCandCap;
    if (!(neutral && shape))
    {
        shippedWalk<BLOCK>(p, shared, sPredecessor);
        return;
    }

    float* const sEdges = shared.mass;
    float* const sW = shared.mass + edgeSpan;
    float* const sProb = reinterpret_cast<float*>(shared.count);
    float* const sBase = sProb + edgeSpan;
    float* const sKept = sBase + static_cast<size_t>(cands) * nVec;  // codespell:ignore
    float* const sTotal = sKept + static_cast<size_t>(cands) * nVec; // codespell:ignore
    int* const sArg = reinterpret_cast<int*>(sTotal + cands);
    float* const sUnary = shared.cand;
    size_t const cell0 = static_cast<size_t>(b) * steps;
    {
        float const* const gEdges = p.edges + cell0 * topK * topK;
        float const* const gUnary = p.unary + cell0 * topK;
        for (size_t i = tid; i < edgeSpan; i += BLOCK)
        {
            sEdges[i] = gEdges[i];
        }
        for (int i = tid; i < cands; i += BLOCK)
        {
            sUnary[i] = gUnary[i];
        }
    }
    float const tempInv = rp.tempInv;
    if (tid < steps)
    {
        // The position's draw: the stream the shipped body seeds from this offset (per-row Philox).
        uint64_t const off = static_cast<uint64_t>(p.offset[b] + (p.slotBase + tid) * p.slotSpan);
        // initRowRng reads seed[row] / offset[row]: pass the request's own entries as row 0.
        FusedSamplingParams rng;
        rng.seed = reinterpret_cast<uint64_t const*>(p.seed + b);
        rng.offset = &off;
        rng.perRowRng = true;
        curandStatePhilox4_32_10_t state;
        initRowRng(rng, 0, &state);
        sUniform[tid] = curand_uniform(&state);
    }
    __syncthreads();

    // Every candidate row: row r = (position r / topK, predecessor r % topK) on lane group (tid / group).
    int const lane = tid & 31;
    int const glane = lane & (group - 1);
    int const groupsPerCta = BLOCK / group;
    for (int r0 = 0; r0 < cands; r0 += groupsPerCta)
    {
        int const r = r0 + tid / group;
        bool const live = r < cands;
        int const t = live ? r / topK : 0;
        int const pred = live ? r % topK : 0;
        float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        OnlineSoftmax local{-FLT_MAX, 0.0f, 0};
        bool const holds = live && glane < nVec;
        if (holds)
        {
            float const* const u = sUnary + static_cast<size_t>(t) * topK;
            float const* const e = sEdges + (static_cast<size_t>(t) * topK + pred) * topK;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                int const i = 4 * glane + j;
                float score = u[i] + e[i];
                if (isnan(score) || isinf(score))
                {
                    score = 0.0f;
                }
                x[j] = score;
                local = combineOnlineSoftmax(local, OnlineSoftmax{__fmul_rn(score, tempInv), 1.0f, i});
            }
        }
        // Pass 1: warp 0's shuffle tree restricted to the group (shfl_down, offsets 1, 2, ..).
        for (int o = 1; o < group; o <<= 1)
        {
            OnlineSoftmax other;
            other.max = __shfl_down_sync(0xffffffffu, local.max, o, group);
            other.sum = __shfl_down_sync(0xffffffffu, local.sum, o, group);
            other.argmax = __shfl_down_sync(0xffffffffu, local.argmax, o, group);
            if (glane + o < group)
            {
                local = combineOnlineSoftmax(local, other);
            }
        }
        float const maxScaled = __shfl_sync(0xffffffffu, local.max, 0, group);
        float const keptMass = __shfl_sync(0xffffffffu, local.sum, 0, group);
        int const argmax = __shfl_sync(0xffffffffu, local.argmax, 0, group);
        // Pass 5: weights, probabilities, this lane's kept mass.
        float const scale = 1.0f / keptMass;
        float localKept = 0.0f;
        if (holds)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                int const i = 4 * glane + j;
                float const w = __expf(__fmul_rn(x[j], tempInv) - maxScaled);
                sW[static_cast<size_t>(r) * topK + i] = w;
                sProb[static_cast<size_t>(r) * topK + i] = w >= 0.0f ? w * scale : 0.0f;
                if (w >= 0.0f)
                {
                    localKept += w;
                }
            }
        }
        // Pass 6's exclusive prefix: the left-to-right sum of the group's lanes 0..glane-1.
        float base = 0.0f;
        for (int v = 0; v < nVec; ++v)
        {
            float const m = __shfl_sync(0xffffffffu, localKept, v, group);
            if (v < glane)
            {
                base += m;
            }
        }
        if (holds)
        {
            sBase[static_cast<size_t>(r) * nVec + glane] = base;
            sKept[static_cast<size_t>(r) * nVec + glane] = localKept; // codespell:ignore
            if (glane == 0)
            {
                sTotal[r] = keptMass;
                sArg[r] = argmax;
            }
        }
    }
    __syncthreads();

    // The walk: one thread, the shipped draw and re-walk on the stored values.
    if (tid == 0)
    {
        int pred = 0;
        for (int t = 0; t < steps; ++t)
        {
            int const r = t * topK + pred;
            float const target = sUniform[t] * sTotal[r];
            int token = -1;
            for (int v = 0; v < nVec && token < 0; ++v)
            {
                float const base = sBase[r * nVec + v];
                float const kept = sKept[r * nVec + v]; // codespell:ignore
                if (target >= base && target < base + kept)
                {
                    float running = base;
                    for (int j = 0; j < 4; ++j)
                    {
                        float const w = sW[static_cast<size_t>(r) * topK + 4 * v + j];
                        if (!(w < 0.0f))
                        {
                            running += w;
                            if (running > target)
                            {
                                token = 4 * v + j;
                                break;
                            }
                        }
                    }
                }
            }
            int const pick = token >= 0 ? token : sArg[r];
            int const index = pick < 0 ? 0 : (pick > topK - 1 ? topK - 1 : pick);
            sPick[t] = pick;
            sPath[t] = index;
            pred = index;
        }
    }
    __syncthreads();

    // The visited rows' writes.
    for (int k = tid; k < cands; k += BLOCK)
    {
        int const t = k / topK;
        int const i = k % topK;
        int const r = t * topK + (t == 0 ? 0 : sPath[t - 1]);
        size_t const cell = cell0 + t;
        size_t const stepRows = static_cast<size_t>(t) * p.numRows;
        float score = sUnary[static_cast<size_t>(t) * topK + i] + sEdges[static_cast<size_t>(r) * topK + i];
        if (isnan(score) || isinf(score))
        {
            score = 0.0f;
        }
        p.rows[(stepRows + b) * topK + i] = score;
        float const prob = sProb[static_cast<size_t>(r) * topK + i];
        p.probs[(stepRows + b) * topK + i] = prob;
        if (p.draftProbs != nullptr)
        {
            float* const dst = p.draftProbs + p.slots[b] * p.draftProbsSlotStride + t * p.draftProbsStepStride;
            dst[p.ids[cell * topK + i]] = prob;
        }
        if (i == 0)
        {
            p.offsets[stepRows + b] = p.offset[b] + (p.slotBase + t) * p.slotSpan;
            p.picks[stepRows + b] = sPick[t];
            p.tokens[cell] = static_cast<int32_t>(p.ids[cell * topK + sPath[t]]);
        }
    }
}

// The same walk in two launches. A position's row depends on the walk only through its predecessor, one of
// top_k candidates, and its Philox offset does not depend on the walk at all. So the lattice kernel draws every
// (position, predecessor) row at once: grid (B, top_k, K), CTA (b, pred, t) writes the row the serial kernel
// would write at position t under predecessor pred (the same single FP32 add and nan_to_num) and the offset of
// position t, then runs the shipped body on scratch laid out [t][pred][row], so the body's row is blockIdx.x == b
// with request b's parameters and seed, as in the serial kernel. Position 0 reads predecessor 0 only. The walk
// kernel then follows the drawn indices from predecessor 0, clamps each as the serial kernel does, and writes
// the tokens, the [K, B, top_k] distributions and the draft_probs rows from the drawn lattice rows: the values
// the serial kernel writes, bit for bit (each one is the same body's output on the same row, parameters and
// offset). The lattice draws top_k - 1 rows per position that the walk discards.
template <int BLOCK>
__global__ void draftPathLatticeKernel(DraftPathSampleParams p)
{
    __shared__ FusedSamplingShared<BLOCK> shared;
    int const b = blockIdx.x;
    int const predecessor = blockIdx.y;
    int const t = blockIdx.z;
    if (t == 0 && predecessor != 0)
    {
        return;
    }
    int const tid = threadIdx.x;
    int const topK = p.topK;
    size_t const cell = static_cast<size_t>(b) * p.numSteps + t;
    size_t const laneRows = (static_cast<size_t>(t) * topK + predecessor) * p.numRows;
    float* const rows = p.latRows + laneRows * topK;
    if (tid < topK)
    {
        float score = p.unary[cell * topK + tid] + p.edges[(cell * topK + predecessor) * topK + tid];
        // nan_to_num(nan=0, posinf=0, neginf=0).
        if (isnan(score) || isinf(score))
        {
            score = 0.0f;
        }
        rows[static_cast<size_t>(b) * topK + tid] = score;
    }
    if (tid == 0)
    {
        p.latOffsets[laneRows + b] = p.offset[b] + (p.slotBase + t) * p.slotSpan;
    }
    __syncthreads();

    FusedSamplingParams fs;
    fs.logits = rows;
    fs.temperatures = p.temperatures;
    fs.topKs = p.topKs;
    fs.topPs = p.topPs;
    fs.minPs = p.minPs;
    fs.seed = reinterpret_cast<uint64_t const*>(p.seed);
    fs.offset = reinterpret_cast<uint64_t const*>(p.latOffsets + laneRows);
    fs.perRowRng = true;
    fs.outputTokens = p.latPicks + laneRows;
    fs.outputProbs = p.latProbs + laneRows * topK;
    fs.numRows = p.numRows;
    fs.vocabSize = topK;
    fusedSamplingBody<float, BLOCK, true, true>(fs, shared);
}

//! One warp per request; launched as a programmatic dependent of draftPathLatticeKernel (waits before any load).
__global__ void draftPathWalkKernel(DraftPathSampleParams p)
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int const b = blockIdx.x;
    int const lane = threadIdx.x;
    int const topK = p.topK;
    int predecessor = 0;
    for (int t = 0; t < p.numSteps; ++t)
    {
        size_t const cell = static_cast<size_t>(b) * p.numSteps + t;
        size_t const laneRows = (static_cast<size_t>(t) * topK + predecessor) * p.numRows;
        int index = p.latPicks[laneRows + b];
        index = index < 0 ? 0 : (index > topK - 1 ? topK - 1 : index);
        float const* const drawn = p.latProbs + (laneRows + b) * topK;
        float* const proposal = p.probs + (static_cast<size_t>(t) * p.numRows + b) * topK;
        for (int j = lane; j < topK; j += 32)
        {
            float const value = drawn[j];
            proposal[j] = value;
            if (p.draftProbs != nullptr)
            {
                p.draftProbs[p.slots[b] * p.draftProbsSlotStride + t * p.draftProbsStepStride
                    + p.ids[cell * topK + j]]
                    = value;
            }
            if (p.cqIds != nullptr)
            {
                int64_t const at = p.cqSlots[b] * p.cqSlotStride + t * p.cqStepStride + j;
                p.cqIds[at] = static_cast<int32_t>(p.ids[cell * topK + j]);
                p.cqP[at] = value;
            }
        }
        if (lane == 0)
        {
            p.tokens[cell] = static_cast<int32_t>(p.ids[cell * topK + index]);
        }
        predecessor = index;
    }
    if (p.cqIds != nullptr && lane == 0)
    {
        p.cqValid[p.cqSlots[b]] = 1;
    }
}

} // namespace fusedSampling
} // namespace kernels
} // namespace tensorrt_llm
