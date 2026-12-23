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

// Block verification (arXiv:2403.10444, Algorithm 2) as speculative/block_verification.py's block_verify computes it,
// bit for bit, reading the draft rows in place. Every float operation is the stock operation on the same operands with
// the same rounding: __fmul_rn / __fsub_rn / __fadd_rn / __fdiv_rn (no contraction), logf / expf from the CUDA math
// library (torch's log / exp kernels call them), torch's NaN handling in clamp / clamp_min / nan_to_num, and the
// float64 comparison u <= h. The residual sums are the stock torch.sum on [batch, vocab] rows (the caller runs them).
// With `probLens`, draft positions j >= probLens[r] are fixed proposals: their row is read as the one-hot of the
// drafted token (1 at the token, 0 elsewhere), the rows the stock path builds with torch.where before it verifies.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/specBlockVerify.h"

#include <cfloat>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31Sm103Dep
{
namespace
{

constexpr int kThreads = 256;
constexpr int kIters = kBlockVerifyChunk / (kThreads * 4);
constexpr uint8_t kFlagPositive = 1;
constexpr uint8_t kFlagNan = 2;
constexpr uint8_t kFlagNotDistribution = 4;

// lowbias32, the finalizer block_verification._mix_u32 applies.
__device__ __forceinline__ uint32_t mixU32(uint32_t v)
{
    v ^= v >> 16;
    v *= 0x7FEB352Du;
    v ^= v >> 15;
    v *= 0x846CA68Bu;
    v ^= v >> 16;
    return v;
}

// counter_uniforms(seed, offset, n)[row, draw]: the same hash on the same 32-bit halves, then (bits + 0.5) * 2^-32 in
// float64 (both steps exact).
__device__ __forceinline__ double counterUniform(int64_t seed, int64_t offset, uint32_t draw)
{
    uint64_t const s = static_cast<uint64_t>(seed);
    uint64_t const o = static_cast<uint64_t>(offset);
    uint32_t key = mixU32(static_cast<uint32_t>(s) ^ 0x5BD1E995u);
    key = mixU32(key ^ static_cast<uint32_t>(s >> 32));
    key = mixU32(key ^ static_cast<uint32_t>(o));
    key = mixU32(key ^ static_cast<uint32_t>(o >> 32));
    uint32_t const bits = mixU32(mixU32(key ^ draw));
    return __dmul_rn(__dadd_rn(static_cast<double>(bits), 0.5), 0x1p-32);
}

// nan_to_num(where(q > 0, log(p) - log(q), -inf), nan=-inf): NaN -> -inf, +inf -> FLT_MAX, -inf -> -FLT_MAX.
__device__ __forceinline__ float logRatio(float p, float q)
{
    float const lr = (q > 0.0f) ? __fsub_rn(logf(p), logf(q)) : -INFINITY;
    if (isnan(lr))
    {
        return -INFINITY;
    }
    if (lr == INFINITY)
    {
        return FLT_MAX;
    }
    if (lr == -INFINITY)
    {
        return -FLT_MAX;
    }
    return lr;
}

// clamp(running + lr, max=0), NaN kept as torch's clamp keeps it.
__device__ __forceinline__ float chainStep(float running, float lr)
{
    float const s = __fadd_rn(running, lr);
    return isnan(s) ? s : fminf(s, 0.0f);
}

// (p * w - q).clamp_min(0): two roundings, as the stock mul and sub kernels round; NaN kept as torch's clamp_min.
__device__ __forceinline__ float residualEntry(float w, float p, float q)
{
    float const x = __fsub_rn(__fmul_rn(p, w), q);
    return isnan(x) ? x : fmaxf(x, 0.0f);
}

// Whether a draft prob fails _is_distribution's test (outside [0, 1], or NaN).
__device__ __forceinline__ bool notDistribution(float q)
{
    return !(q >= 0.0f && q <= 1.0f);
}

// Entry x of a fixed proposal's row: the one-hot of the drafted token (compared unclamped, as the stock
// `tokens == arange(V)` compares it).
__device__ __forceinline__ float oneHot(int64_t x, int32_t token)
{
    return x == static_cast<int64_t>(token) ? 1.0f : 0.0f;
}

__device__ __forceinline__ float4 oneHot4(int64_t x0, int32_t token)
{
    return make_float4(oneHot(x0, token), oneHot(x0 + 1, token), oneHot(x0 + 2, token), oneHot(x0 + 3, token));
}

// The first fixed draft position of row r: probLens[r], or past the drafts without probLens.
__device__ __forceinline__ int firstFixed(BlockVerifyRows const& rows, int r)
{
    return rows.probLens != nullptr ? rows.probLens[r] : rows.numDrafts;
}

__device__ __forceinline__ float const* draftRow(BlockVerifyRows const& rows, int r)
{
    int64_t const srow = rows.slotIds != nullptr ? rows.slotIds[r] : static_cast<int64_t>(r);
    return rows.draft + srow * rows.draftRowStride;
}

// On a full warp: w_0..w_{n-1} of row r (w_i = exp(log_w_i)) into sW, by lane 0. Lanes i < n read the drafted token's
// target and draft probs (the token clamped to [0, V - 1] as the stock gather's index is; at a fixed position, from
// fixedFrom on, the draft prob is its one-hot's entry there).
__device__ __forceinline__ void rowWeights(
    BlockVerifyRows const& rows, float const* pRow0, float const* qRow0, int r, int n, int fixedFrom, float* sW)
{
    int const lane = threadIdx.x & 31;
    float lr = 0.0f;
    if (lane < n)
    {
        int32_t const raw = rows.tokens[static_cast<int64_t>(r) * rows.numDrafts + lane];
        int64_t t = raw;
        t = t < 0 ? 0 : (t > rows.vocab - 1 ? rows.vocab - 1 : t);
        float const q
            = lane >= fixedFrom ? oneHot(t, raw) : qRow0[static_cast<int64_t>(lane) * rows.draftPosStride + t];
        lr = logRatio(pRow0[static_cast<int64_t>(lane) * rows.vocab + t], q);
    }
    float running = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        running = chainStep(running, __shfl_sync(0xffffffffu, lr, i));
        if (lane == 0)
        {
            sW[i] = expf(running);
        }
    }
}

__global__ void __launch_bounds__(kThreads)
    blockResidualKernel(BlockVerifyRows rows, float* __restrict__ residual, uint8_t* __restrict__ flags, int chunks)
{
    __shared__ float sW[kBlockVerifyMaxDrafts];
    int const chunk = blockIdx.x;
    int const j = blockIdx.y;
    int const r = blockIdx.z;
    int const K = rows.numDrafts;
    int const fixedFrom = firstFixed(rows, r);
    bool const fixed = j >= fixedFrom;
    int32_t const token = rows.tokens[static_cast<int64_t>(r) * K + j];
    float const* pBase = rows.target + static_cast<int64_t>(r) * (K + 1) * rows.vocab;
    float const* qBase = draftRow(rows, r);
    float4 const* p4 = reinterpret_cast<float4 const*>(pBase + static_cast<int64_t>(j) * rows.vocab);
    float4 const* q4 = reinterpret_cast<float4 const*>(qBase + static_cast<int64_t>(j) * rows.draftPosStride);
    int64_t const n4 = rows.vocab / 4;
    int64_t const base = static_cast<int64_t>(chunk) * (kBlockVerifyChunk / 4) + threadIdx.x;
    float4 pv[kIters];
    float4 qv[kIters];
#pragma unroll
    for (int it = 0; it < kIters; ++it)
    {
        int64_t const i = base + it * kThreads;
        if (i < n4)
        {
            pv[it] = p4[i];
            qv[it] = fixed ? oneHot4(4 * i, token) : q4[i];
        }
    }
    if (threadIdx.x < 32 && j > 0)
    {
        rowWeights(rows, pBase, qBase, r, j, fixedFrom, sW);
    }
    __syncthreads();
    float const w = j > 0 ? sW[j - 1] : 1.0f;
    float4* o4 = j > 0
        ? reinterpret_cast<float4*>(residual + (static_cast<int64_t>(j - 1) * rows.batch + r) * rows.vocab)
        : nullptr;
    bool pos = false;
    bool nan = false;
    bool notDist = false;
#pragma unroll
    for (int it = 0; it < kIters; ++it)
    {
        int64_t const i = base + it * kThreads;
        if (i < n4)
        {
            float4 const p = pv[it];
            float4 const q = qv[it];
            float4 x;
            x.x = residualEntry(w, p.x, q.x);
            x.y = residualEntry(w, p.y, q.y);
            x.z = residualEntry(w, p.z, q.z);
            x.w = residualEntry(w, p.w, q.w);
            pos |= (x.x > 0.0f) | (x.y > 0.0f) | (x.z > 0.0f) | (x.w > 0.0f);
            nan |= isnan(x.x) | isnan(x.y) | isnan(x.z) | isnan(x.w);
            notDist |= notDistribution(q.x) | notDistribution(q.y) | notDistribution(q.z) | notDistribution(q.w);
            if (o4 != nullptr)
            {
                o4[i] = x;
            }
        }
    }
    int const anyPos = __syncthreads_or(pos);
    int const anyNan = __syncthreads_or(nan);
    int const anyNotDist = __syncthreads_or(notDist);
    if (threadIdx.x == 0)
    {
        flags[(static_cast<int64_t>(r) * K + j) * chunks + chunk] = static_cast<uint8_t>(
            (anyPos ? kFlagPositive : 0) | (anyNan ? kFlagNan : 0) | (anyNotDist ? kFlagNotDistribution : 0));
    }
}

__global__ void __launch_bounds__(kThreads) blockEmitKernel(BlockVerifyRows rows, float const* __restrict__ mass,
    uint8_t const* __restrict__ flags, int64_t const* __restrict__ seed, int64_t const* __restrict__ offset,
    float* __restrict__ weights, int32_t* __restrict__ acceptedLen, int chunks)
{
    __shared__ float sW[kBlockVerifyMaxDrafts];
    __shared__ int sLen;
    __shared__ int sUseResidual;
    int const chunk = blockIdx.x;
    int const r = blockIdx.y;
    int const K = rows.numDrafts;
    float const* pBase = rows.target + static_cast<int64_t>(r) * (K + 1) * rows.vocab;
    float const* qBase = draftRow(rows, r);
    int const fixedFrom = firstFixed(rows, r);
    if (threadIdx.x < 32)
    {
        int const lane = threadIdx.x;
        rowWeights(rows, pBase, qBase, r, K, fixedFrom, sW);
        // Per draft row j: the OR of its chunks' flags.
        uint8_t const* rowFlags = flags + static_cast<int64_t>(r) * K * chunks;
        int rowBits[kBlockVerifyMaxDrafts];
        for (int j = 0; j < K; ++j)
        {
            int bits = 0;
            for (int c = lane; c < chunks; c += 32)
            {
                bits |= rowFlags[static_cast<int64_t>(j) * chunks + c];
            }
            rowBits[j] = __reduce_or_sync(0xffffffffu, bits);
        }
        __syncwarp();
        if (lane == 0)
        {
            // h_j = mass_j / denom where q_{j+1} is a distribution and denom = mass_j + 1 - w_j > 0, 1 where the
            // denominator is 0, else 0 (j < K - 1); h_{K-1} = w_{K-1}. L: the largest j + 1 with u_j <= h_j, else 0.
            int len = 0;
            for (int i = 0; i < K; ++i)
            {
                float h = sW[i];
                if (i < K - 1)
                {
                    bool const valid = (rowBits[i + 1] & kFlagNotDistribution) == 0;
                    float const m = mass[static_cast<int64_t>(i) * rows.batch + r];
                    float const denom = __fsub_rn(__fadd_rn(m, 1.0f), sW[i]);
                    h = (valid && denom > 0.0f) ? __fdiv_rn(m, denom) : ((valid && denom == 0.0f) ? 1.0f : 0.0f);
                }
                if (counterUniform(seed[r], offset[r], static_cast<uint32_t>(i)) <= static_cast<double>(h))
                {
                    len = i + 1;
                }
            }
            sLen = len;
            // The emitted row's residual is usable where the bonus is not drawn, its draft row is a distribution and
            // its sum is above 0 (an entry above 0 and no NaN: every entry is a clamp_min(0) result).
            int const bits = len < K ? rowBits[len] : 0;
            sUseResidual = (len < K) && (bits & kFlagPositive) && !(bits & kFlagNan) && !(bits & kFlagNotDistribution);
        }
    }
    __syncthreads();
    int const len = sLen;
    bool const useResidual = sUseResidual != 0;
    float const wPrev = len == 0 ? 1.0f : sW[len - 1];
    float4 const* p4 = reinterpret_cast<float4 const*>(pBase + static_cast<int64_t>(len) * rows.vocab);
    int const qPos = len < K ? len : K - 1;
    bool const qFixed = qPos >= fixedFrom;
    int32_t const qToken = rows.tokens[static_cast<int64_t>(r) * K + qPos];
    float4 const* q4 = reinterpret_cast<float4 const*>(qBase + static_cast<int64_t>(qPos) * rows.draftPosStride);
    float4* o4 = reinterpret_cast<float4*>(weights + static_cast<int64_t>(r) * rows.vocab);
    int64_t const n4 = rows.vocab / 4;
    int64_t const base = static_cast<int64_t>(chunk) * (kBlockVerifyChunk / 4) + threadIdx.x;
#pragma unroll
    for (int it = 0; it < kIters; ++it)
    {
        int64_t const i = base + it * kThreads;
        if (i < n4)
        {
            float4 x = p4[i];
            if (useResidual)
            {
                float4 const q = qFixed ? oneHot4(4 * i, qToken) : q4[i];
                x.x = residualEntry(wPrev, x.x, q.x);
                x.y = residualEntry(wPrev, x.y, q.y);
                x.z = residualEntry(wPrev, x.z, q.z);
                x.w = residualEntry(wPrev, x.w, q.w);
            }
            o4[i] = x;
        }
    }
    if (chunk == 0 && threadIdx.x == 0)
    {
        acceptedLen[r] = len;
    }
}

__global__ void blockAssembleKernel(int32_t const* __restrict__ tokens, int32_t const* __restrict__ acceptedLen,
    void const* __restrict__ emitted, int emittedIsInt64, int32_t* __restrict__ outTokens,
    int32_t* __restrict__ outCounts, int batch, int numDrafts, int64_t vocab)
{
    int const idx = blockIdx.x * blockDim.x + threadIdx.x;
    int const width = numDrafts + 1;
    if (idx >= batch * width)
    {
        return;
    }
    int const r = idx / width;
    int const i = idx - r * width;
    int const len = acceptedLen[r];
    int32_t v = -1;
    if (i < len)
    {
        v = tokens[static_cast<int64_t>(r) * numDrafts + i];
    }
    else if (i == len)
    {
        int64_t e = emittedIsInt64 ? static_cast<int64_t const*>(emitted)[r]
                                   : static_cast<int64_t>(static_cast<int32_t const*>(emitted)[r]);
        e = e < 0 ? 0 : (e > vocab - 1 ? vocab - 1 : e);
        v = static_cast<int32_t>(e);
    }
    outTokens[idx] = v;
    if (i == 0)
    {
        outCounts[r] = len + 1;
    }
}

int chunksOf(int64_t vocab)
{
    return static_cast<int>((vocab + kBlockVerifyChunk - 1) / kBlockVerifyChunk);
}

} // namespace

cudaError_t invokeBlockResidual(BlockVerifyRows const& rows, float* residual, uint8_t* flags, cudaStream_t stream)
{
    int const chunks = chunksOf(rows.vocab);
    dim3 const grid(chunks, static_cast<unsigned>(rows.numDrafts), static_cast<unsigned>(rows.batch));
    blockResidualKernel<<<grid, kThreads, 0, stream>>>(rows, residual, flags, chunks);
    return cudaGetLastError();
}

cudaError_t invokeBlockEmit(BlockVerifyRows const& rows, float const* mass, uint8_t const* flags, int64_t const* seed,
    int64_t const* offset, float* weights, int32_t* acceptedLen, cudaStream_t stream)
{
    int const chunks = chunksOf(rows.vocab);
    dim3 const grid(chunks, static_cast<unsigned>(rows.batch));
    blockEmitKernel<<<grid, kThreads, 0, stream>>>(rows, mass, flags, seed, offset, weights, acceptedLen, chunks);
    return cudaGetLastError();
}

cudaError_t invokeBlockAssemble(int32_t const* tokens, int32_t const* acceptedLen, void const* emitted,
    bool emittedIsInt64, int32_t* outTokens, int32_t* outCounts, int batch, int numDrafts, int64_t vocab,
    cudaStream_t stream)
{
    int const n = batch * (numDrafts + 1);
    blockAssembleKernel<<<(n + 127) / 128, 128, 0, stream>>>(
        tokens, acceptedLen, emitted, emittedIsInt64 ? 1 : 0, outTokens, outCounts, batch, numDrafts, vocab);
    return cudaGetLastError();
}

} // namespace minimaxM31Sm103Dep
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
