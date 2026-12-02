// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "draft_path_sample.cuh"

#include <cuda_pipeline.h>

namespace tensorrt_llm
{
namespace kernels
{
namespace fusedSampling
{

//! The candidate width, and the most positions, the warp walk takes (the edge rows of the positions are staged in
//! the shipped body's 8 KB candidate buffer: 8 positions x 16 x 16 x 4 bytes).
constexpr int kWarpWalkTopK = 16;
constexpr int kWarpWalkMaxSteps = 8;
//! Threads of the shipped fold that hold elements of a 16-wide row: thread v folds elements 4v .. 4v + 3.
constexpr int kWarpWalkVecs = 4;
//! Bytes of the unary scores staged ahead of the candidate ids in the shipped body's mass buffer.
constexpr int kWarpWalkUnaryBytes = kWarpWalkMaxSteps * kWarpWalkTopK * 4;
constexpr unsigned kWarpFull = 0xffffffffu;

__device__ __forceinline__ bool aligned16(void const* ptr)
{
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

//! Whether this request's walk can run on one warp: no filter on its row (the shipped body's branch for a row
//! without top-k, top-p and min-p), the candidate width and position count the staging holds, and every buffer
//! 16-byte aligned (the shipped body's vector branches, and this walk's vector accesses). Block-uniform.
__device__ __forceinline__ bool warpWalkAdmits(DraftPathSampleParams const& p, int b)
{
    if (p.topK != kWarpWalkTopK || p.numSteps < 1 || p.numSteps > kWarpWalkMaxSteps)
    {
        return false;
    }
    if (!aligned16(p.edges) || !aligned16(p.unary) || !aligned16(p.ids) || !aligned16(p.rows) || !aligned16(p.probs))
    {
        return false;
    }
    FusedSamplingParams fs;
    fs.temperatures = p.temperatures;
    fs.topKs = p.topKs;
    fs.topPs = p.topPs;
    fs.minPs = p.minPs;
    fs.vocabSize = p.topK;
    RowParams const rp = loadRowParams(fs, b);
    return !rp.needTopK && !rp.needTopP && !rp.needMinP;
}

//! cub::BlockReduce<OnlineSoftmax, BLOCK> inside a warp: shuffle-down steps of 1, 2, 4, 8, 16, each lane combining
//! its own state with its neighbour's (own state first), guarded as cub's ReduceStep is. The value is meaningful in
//! lane 0.
template <int STEPS>
__device__ __forceinline__ OnlineSoftmax warpReduceOnline(OnlineSoftmax v)
{
    int const lane = threadIdx.x & 31;
#pragma unroll
    for (int s = 0; s < STEPS; ++s)
    {
        int const offset = 1 << s;
        OnlineSoftmax other;
        other.max = __shfl_down_sync(kWarpFull, v.max, offset);
        other.sum = __shfl_down_sync(kWarpFull, v.sum, offset);
        other.argmax = __shfl_down_sync(kWarpFull, v.argmax, offset);
        if (offset + lane <= 31)
        {
            v = combineOnlineSoftmax(v, other);
        }
    }
    return v;
}

//! One request's walk on warp 0 of the block. Returns false (uniformly over the warp) when a scaled score was not
//! finite: the caller then runs the shipped loop for the request.
template <int BLOCK>
__device__ __forceinline__ bool draftPathWalkWarp(
    DraftPathSampleParams const& p, int b, FusedSamplingShared<BLOCK>& shared)
{
    int const lane = threadIdx.x;
    int const steps = p.numSteps;
    int const rows = p.numRows;
    constexpr int kTop = kWarpWalkTopK;

    FusedSamplingParams fs;
    fs.temperatures = p.temperatures;
    fs.topKs = p.topKs;
    fs.topPs = p.topPs;
    fs.minPs = p.minPs;
    fs.vocabSize = kTop;
    RowParams const rp = loadRowParams(fs, b);

    // Staging, all in the shipped body's own shared buffers (unused by this walk): the edge rows [steps][16][16] in
    // the candidate buffer, the unary scores [steps][16] and the candidate ids [steps][16] (int64) in the mass buffer.
    float4* const sEdges = reinterpret_cast<float4*>(shared.cand);
    float4* const sUnary = reinterpret_cast<float4*>(shared.mass);
    int64_t* const sIds = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(shared.mass) + kWarpWalkUnaryBytes);
    float4 const* const gEdges = reinterpret_cast<float4 const*>(p.edges) + static_cast<size_t>(b) * steps * 64;
    float4 const* const gUnary = reinterpret_cast<float4 const*>(p.unary) + static_cast<size_t>(b) * steps * 4;
    longlong2 const* const gIds = reinterpret_cast<longlong2 const*>(p.ids) + static_cast<size_t>(b) * steps * 8;
    longlong2* const sIds2 = reinterpret_cast<longlong2*>(sIds);
#pragma unroll
    for (int i = 0; i < 2 * kWarpWalkMaxSteps; ++i)
    {
        int const idx = lane + i * 32;
        if (idx < steps * 64)
        {
            __pipeline_memcpy_async(sEdges + idx, gEdges + idx, 16);
        }
    }
    if (lane < steps * 4)
    {
        __pipeline_memcpy_async(sUnary + lane, gUnary + lane, 16);
    }
#pragma unroll
    for (int i = 0; i < (kWarpWalkMaxSteps * 8 + 31) / 32; ++i)
    {
        int const idx = lane + i * 32;
        if (idx < steps * 8)
        {
            __pipeline_memcpy_async(sIds2 + idx, gIds + idx, 16);
        }
    }
    __pipeline_commit();

    // Request scalars, loaded while the staging is in flight.
    int64_t const seed = p.seed[b];
    int64_t const offsetBase = p.offset[b];
    float* const slotRows = p.draftProbs != nullptr ? p.draftProbs + p.slots[b] * p.draftProbsSlotStride : nullptr;

    // The Philox uniform of position t: curand_init(seed, kPerRowSubsequenceBase | offset_t, 0) and one
    // curand_uniform, as the shipped body draws it at position t (offset_t = offset + (slotBase + t) * slotSpan).
    float uniform = 0.0f;
    if (lane < steps)
    {
        curandStatePhilox4_32_10_t state;
        uint64_t const off = static_cast<uint64_t>(offsetBase + (p.slotBase + lane) * p.slotSpan);
        curand_init(static_cast<uint64_t>(seed), kPerRowSubsequenceBase | off, 0ull, &state);
        uniform = curand_uniform(&state);
    }

    __pipeline_wait_prior(0);
    __syncwarp();

    int predecessor = 0;
    bool bad = false;
    for (int t = 0; t < steps; ++t)
    {
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        OnlineSoftmax local{-FLT_MAX, 0.0f, 0};
        if (lane < kWarpWalkVecs)
        {
            float4 const un = sUnary[t * 4 + lane];
            float4 const ed = sEdges[(t * kTop + predecessor) * 4 + lane];
            float s[4] = {un.x + ed.x, un.y + ed.y, un.z + ed.z, un.w + ed.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                // nan_to_num(nan=0, posinf=0, neginf=0), then the shipped scaled logit.
                if (isnan(s[j]) || isinf(s[j]))
                {
                    s[j] = 0.0f;
                }
                sc[j] = __fmul_rn(s[j], rp.tempInv);
                bad = bad || !(fabsf(sc[j]) <= FLT_MAX);
                local = combineOnlineSoftmax(local, OnlineSoftmax{sc[j], 1.0f, lane * 4 + j});
            }
        }
        OnlineSoftmax const stats = warpReduceOnline<5>(local);
        float const maxScaled = __shfl_sync(kWarpFull, stats.max, 0);
        float const total = __shfl_sync(kWarpFull, stats.sum, 0);
        int const argmax = __shfl_sync(kWarpFull, stats.argmax, 0);
        // The shipped pass 5: probs = w * (1 / keptMass) for w >= threshold (0), and the per-thread mass of the
        // weights it reads (the partial the sampling scan takes).
        float const scale = 1.0f / total;
        float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float prob[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mass = 0.0f;
        if (lane < kWarpWalkVecs)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                w[j] = __expf(sc[j] - maxScaled);
                prob[j] = w[j] >= 0.0f ? w[j] * scale : 0.0f;
                if (w[j] >= 0.0f)
                {
                    mass += w[j];
                }
            }
        }
        // The shipped pass 6: target = u * keptMass; the exclusive scan of the thread partials (a left fold from 0:
        // cub::BlockScan raking, the partials of threads 0..3 sit in its first segment); the thread whose span holds
        // the target re-walks its weights.
        float const target = __shfl_sync(kWarpFull, uniform, t) * total;
        float const p0 = __shfl_sync(kWarpFull, mass, 0);
        float const p1 = __shfl_sync(kWarpFull, mass, 1);
        float const p2 = __shfl_sync(kWarpFull, mass, 2);
        float base = 0.0f;
        if (lane == 1)
        {
            base = 0.0f + p0;
        }
        else if (lane == 2)
        {
            base = (0.0f + p0) + p1;
        }
        else if (lane == 3)
        {
            base = ((0.0f + p0) + p1) + p2;
        }
        int token = -1;
        if (lane < kWarpWalkVecs && target >= base && target < base + mass)
        {
            float running = base;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                if (w[j] < 0.0f)
                {
                    continue;
                }
                running += w[j];
                if (token < 0 && running > target)
                {
                    token = lane * 4 + j;
                }
            }
        }
        unsigned const hits = __ballot_sync(kWarpFull, token >= 0);
        int index = hits != 0u ? __shfl_sync(kWarpFull, token, __ffs(hits) - 1) : argmax;
        // A degenerate row may yield an out-of-range draw; the shipped loop clamps it before its gather.
        index = index < 0 ? 0 : (index > kTop - 1 ? kTop - 1 : index);

        size_t const cell = static_cast<size_t>(b) * steps + t;
        if (lane < kWarpWalkVecs)
        {
            *reinterpret_cast<float4*>(p.probs + (static_cast<size_t>(t) * rows + b) * kTop + lane * 4)
                = make_float4(prob[0], prob[1], prob[2], prob[3]);
            if (slotRows != nullptr)
            {
                float* const dst = slotRows + t * p.draftProbsStepStride;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    dst[sIds[t * kTop + lane * 4 + j]] = prob[j];
                }
            }
        }
        if (lane == 0)
        {
            p.tokens[cell] = static_cast<int32_t>(sIds[t * kTop + index]);
        }
        predecessor = index;
    }
    return !__any_sync(kWarpFull, bad);
}

//! draftPathSampleKernel (draft_path_sample.cuh) with the one-warp walk in front: one CTA of BLOCK threads per
//! request; a request the walk admits runs it on warp 0, any other request (or one whose walk found a non-finite
//! scaled score) runs the shipped loop on the whole block.
template <int BLOCK>
__global__ void draftPathSampleWarpKernel(DraftPathSampleParams p)
{
    __shared__ FusedSamplingShared<BLOCK> shared;
    __shared__ int sPredecessor;
    __shared__ int sRerun;
    int const b = blockIdx.x;
    int const tid = threadIdx.x;
    int const topK = p.topK;
    if (warpWalkAdmits(p, b))
    {
        if (tid < 32)
        {
            bool const clean = draftPathWalkWarp<BLOCK>(p, b, shared);
            if (tid == 0)
            {
                sRerun = clean ? 0 : 1;
            }
        }
        __syncthreads();
        if (sRerun == 0)
        {
            return;
        }
    }
    // The shipped loop, statement for statement.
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

} // namespace fusedSampling
} // namespace kernels
} // namespace tensorrt_llm

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <climits>
#include <cstdint>
#include <optional>
#include <tuple>

namespace
{
namespace fs = tensorrt_llm::kernels::fusedSampling;

void checkRowVector(at::Tensor const& t, char const* name, at::ScalarType dtype, int64_t rows)
{
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype");
    TORCH_CHECK(t.dim() == 1 && t.size(0) >= rows, name, " must be a 1D tensor of at least numRows entries");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

//! draftPathSample (head_sampler.cu) with draftPathSampleWarpKernel in the launch: the [B, K] int32 draft tokens and
//! the [K, B, top_k] distributions the positions were drawn from; with draft_probs, also each position's
//! distribution in its request's slot row at the candidates' vocabulary ids (the caller zeroes those rows first).
std::tuple<at::Tensor, at::Tensor> draftPathSampleWarp(at::Tensor const& edges, at::Tensor const& unary,
    at::Tensor const& ids, at::Tensor const& temperatures, at::Tensor const& topKs, at::Tensor const& topPs,
    at::Tensor const& minPs, at::Tensor const& seed, at::Tensor const& offset, int64_t slotBase, int64_t slotSpan,
    std::optional<at::Tensor> const& draftProbs, std::optional<at::Tensor> const& slots)
{
    TORCH_CHECK(unary.is_cuda() && unary.dim() == 3 && unary.scalar_type() == at::kFloat && unary.is_contiguous(),
        "unary must be a contiguous FP32 [B, K, top_k] CUDA tensor");
    int64_t const rows = unary.size(0);
    int64_t const steps = unary.size(1);
    int64_t const topK = unary.size(2);
    TORCH_CHECK(rows >= 1 && rows <= INT32_MAX && steps >= 1 && topK >= 1 && topK <= fs::kNarrowBlock,
        "unary shape out of range");
    TORCH_CHECK(edges.scalar_type() == at::kFloat && edges.is_contiguous()
            && edges.sizes() == at::IntArrayRef({rows, steps, topK, topK}),
        "edges must be a contiguous FP32 [B, K, top_k, top_k] tensor");
    TORCH_CHECK(ids.scalar_type() == at::kLong && ids.is_contiguous() && ids.sizes() == unary.sizes(),
        "candidate ids must be a contiguous int64 [B, K, top_k] tensor");
    checkRowVector(temperatures, "temperatures", at::kFloat, rows);
    checkRowVector(topKs, "top_ks", at::kInt, rows);
    checkRowVector(topPs, "top_ps", at::kFloat, rows);
    checkRowVector(minPs, "min_ps", at::kFloat, rows);
    checkRowVector(seed, "seed", at::kLong, rows);
    checkRowVector(offset, "offset", at::kLong, rows);
    TORCH_CHECK(draftProbs.has_value() == slots.has_value(), "draft_probs and slots go together");
    at::cuda::CUDAGuard guard(unary.device());

    auto const options = unary.options();
    auto rowScratch = at::empty({steps, rows, topK}, options);
    auto probs = at::empty({steps, rows, topK}, options);
    auto offsets = at::empty({steps, rows}, options.dtype(at::kLong));
    auto picks = at::empty({steps, rows}, options.dtype(at::kInt));
    auto tokens = at::empty({rows, steps}, options.dtype(at::kInt));

    fs::DraftPathSampleParams p;
    p.edges = edges.data_ptr<float>();
    p.unary = unary.data_ptr<float>();
    p.ids = ids.data_ptr<int64_t>();
    p.temperatures = temperatures.data_ptr<float>();
    p.topKs = topKs.data_ptr<int32_t>();
    p.topPs = topPs.data_ptr<float>();
    p.minPs = minPs.data_ptr<float>();
    p.seed = seed.data_ptr<int64_t>();
    p.offset = offset.data_ptr<int64_t>();
    p.slotBase = slotBase;
    p.slotSpan = slotSpan;
    p.rows = rowScratch.data_ptr<float>();
    p.probs = probs.data_ptr<float>();
    p.offsets = offsets.data_ptr<int64_t>();
    p.picks = picks.data_ptr<int32_t>();
    p.tokens = tokens.data_ptr<int32_t>();
    if (draftProbs.has_value())
    {
        auto const& dp = draftProbs.value();
        auto const& sl = slots.value();
        TORCH_CHECK(
            dp.is_cuda() && dp.scalar_type() == at::kFloat && dp.dim() == 3 && dp.stride(2) == 1 && dp.size(1) >= steps,
            "draft_probs must be an FP32 [slots, >= K, vocab] tensor with unit vocabulary stride");
        checkRowVector(sl, "slots", at::kLong, rows);
        p.draftProbs = dp.data_ptr<float>();
        p.slots = sl.data_ptr<int64_t>();
        p.draftProbsSlotStride = dp.stride(0);
        p.draftProbsStepStride = dp.stride(1);
    }
    p.numRows = static_cast<int32_t>(rows);
    p.numSteps = static_cast<int32_t>(steps);
    p.topK = static_cast<int32_t>(topK);
    // The shipped launcher's block: 1024 threads up to kWideBlockMaxRows rows, else 512.
    auto stream = at::cuda::getCurrentCUDAStream();
    if (rows <= fs::kWideBlockMaxRows)
    {
        fs::draftPathSampleWarpKernel<fs::kWideBlock>
            <<<dim3(static_cast<unsigned>(rows)), dim3(fs::kWideBlock), 0, stream>>>(p);
    }
    else
    {
        fs::draftPathSampleWarpKernel<fs::kNarrowBlock>
            <<<dim3(static_cast<unsigned>(rows)), dim3(fs::kNarrowBlock), 0, stream>>>(p);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {tokens, probs};
}

} // namespace

TORCH_LIBRARY(musespark_open_draft_walk_warp, m)
{
    m.def(
        "draft_path_sample(Tensor edges, Tensor unary, Tensor ids, Tensor temperatures, Tensor top_ks, "
        "Tensor top_ps, Tensor min_ps, Tensor seed, Tensor offset, int slot_base, int slot_span, "
        "Tensor(a!)? draft_probs, Tensor? slots) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(musespark_open_draft_walk_warp, CUDA, m)
{
    m.impl("draft_path_sample", &draftPathSampleWarp);
}
