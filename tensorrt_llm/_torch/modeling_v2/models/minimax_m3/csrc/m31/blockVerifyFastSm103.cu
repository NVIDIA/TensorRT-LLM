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

// Block verification (arXiv:2403.10444, Algorithm 2) as speculative/block_verification.py computes it, bit for bit.
// Every float operation is the stock operation on the same operands with the same rounding: __fmul_rn / __fsub_rn /
// __fadd_rn / __fdiv_rn (no contraction; the file is also built with -fmad=false), logf / expf from the CUDA math
// library (torch's log / exp kernels call them), torch's NaN handling in clamp / clamp_min / nan_to_num, and the
// float64 comparison u <= h. The residual sums are the stock torch.sum on [batch, vocab] slices (the caller runs them).
// With `probLens`, draft positions j >= probLens[r] are fixed proposals: their row is read as the one-hot of the
// drafted token (1 at the token, 0 elsewhere), the rows the stock path builds with torch.where before it verifies.
#include "minimax_m3/csrc/m31/blockVerifyFastSm103.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cfloat>
#include <cstdint>

#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{
namespace
{

constexpr int kThreads = 256;
constexpr int kIters = 8;
constexpr int kChunk = kThreads * 4 * kIters; // vocabulary entries per CTA
constexpr int kMaxDrafts = 16;
constexpr uint8_t kFlagPositive = 1;
constexpr uint8_t kFlagNan = 2;
constexpr uint8_t kFlagNotDistribution = 4;

// lowbias32, the finalizer block_verification._mix_u32 applies to int64 tensors holding uint32 values.
__device__ __forceinline__ uint32_t mix_u32(uint32_t v)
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
__device__ __forceinline__ double counter_uniform(int64_t seed, int64_t offset, uint32_t draw)
{
    const uint64_t s = static_cast<uint64_t>(seed);
    const uint64_t o = static_cast<uint64_t>(offset);
    uint32_t key = mix_u32(static_cast<uint32_t>(s) ^ 0x5BD1E995u);
    key = mix_u32(key ^ static_cast<uint32_t>(s >> 32));
    key = mix_u32(key ^ static_cast<uint32_t>(o));
    key = mix_u32(key ^ static_cast<uint32_t>(o >> 32));
    const uint32_t bits = mix_u32(mix_u32(key ^ draw));
    return __dmul_rn(__dadd_rn(static_cast<double>(bits), 0.5), 0x1p-32);
}

// nan_to_num(where(q > 0, log(p) - log(q), -inf), nan=-inf): NaN -> -inf, +inf -> FLT_MAX, -inf -> -FLT_MAX.
__device__ __forceinline__ float log_ratio(float p, float q)
{
    float const lr = (q > 0.0f) ? __fsub_rn(logf(p), logf(q)) : -INFINITY;
    if (isnan(lr))
        return -INFINITY;
    if (lr == INFINITY)
        return FLT_MAX;
    if (lr == -INFINITY)
        return -FLT_MAX;
    return lr;
}

// clamp(running + lr, max=0), NaN kept as torch's clamp keeps it.
__device__ __forceinline__ float chain_step(float running, float lr)
{
    float const s = __fadd_rn(running, lr);
    return isnan(s) ? s : fminf(s, 0.0f);
}

// (w * p - q).clamp_min(0): two roundings, as the stock mul and sub kernels round; NaN kept as torch's clamp_min.
__device__ __forceinline__ float residual_entry(float w, float p, float q)
{
    float const x = __fsub_rn(__fmul_rn(w, p), q);
    return isnan(x) ? x : fmaxf(x, 0.0f);
}

// Whether a draft prob fails block_verification._is_distribution's test (outside [0, 1], or NaN).
__device__ __forceinline__ bool not_distribution(float q)
{
    return !(q >= 0.0f && q <= 1.0f);
}

// Entry x of a fixed proposal's row: the one-hot of the drafted token (compared unclamped, as the stock
// `tokens == arange(V)` compares it).
__device__ __forceinline__ float one_hot(int64_t x, int token)
{
    return x == static_cast<int64_t>(token) ? 1.0f : 0.0f;
}

__device__ __forceinline__ float4 one_hot4(int64_t x0, int token)
{
    return make_float4(one_hot(x0, token), one_hot(x0 + 1, token), one_hot(x0 + 2, token), one_hot(x0 + 3, token));
}

// The first fixed draft position of row r: probLens[r], or past the drafts without `probLens`.
__device__ __forceinline__ int first_fixed(int const* __restrict__ prob_lens, int r, int num_drafts)
{
    return prob_lens != nullptr ? prob_lens[r] : num_drafts;
}

// On a full warp: w_0..w_{n-1} of row r (w_i = exp(log_w_i)) into s_w, by lane 0. Lanes i < n read the drafted
// token's target and draft probs (the token clamped to [0, V - 1] as the stock gather's index is; a fixed position's
// draft prob is its one-hot's entry there).
__device__ __forceinline__ void row_weights(float const* __restrict__ p_row0, int64_t vocab,
    float const* __restrict__ q_row0, int64_t q_pos_stride, int const* __restrict__ tok, int n, int fixed_from,
    float* s_w)
{
    int const lane = threadIdx.x & 31;
    float lr = 0.0f;
    if (lane < n)
    {
        int const raw = tok[lane];
        int64_t t = raw;
        t = t < 0 ? 0 : (t > vocab - 1 ? vocab - 1 : t);
        float const q = lane >= fixed_from ? one_hot(t, raw) : q_row0[static_cast<int64_t>(lane) * q_pos_stride + t];
        lr = log_ratio(p_row0[static_cast<int64_t>(lane) * vocab + t], q);
    }
    float running = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        running = chain_step(running, __shfl_sync(0xffffffffu, lr, i));
        if (lane == 0)
            s_w[i] = expf(running);
    }
}

__device__ __forceinline__ float4 residual4(float w, float4 p, float4 q, bool& pos, bool& nan)
{
    float4 x;
    x.x = residual_entry(w, p.x, q.x);
    x.y = residual_entry(w, p.y, q.y);
    x.z = residual_entry(w, p.z, q.z);
    x.w = residual_entry(w, p.w, q.w);
    pos |= (x.x > 0.0f) | (x.y > 0.0f) | (x.z > 0.0f) | (x.w > 0.0f);
    nan |= isnan(x.x) | isnan(x.y) | isnan(x.z) | isnan(x.w);
    return x;
}

// Grid (chunks, K, B). Position j: residual of candidate row L = j (w_{j-1} p_j - q_j, w_{-1} = 1); rows j >= 1 are
// the look-ahead residual [K - 1, B, V] (slice j - 1), every j gets its chunk's flags.
__global__ void __launch_bounds__(kThreads) BlockResidualKernel(float const* __restrict__ target,
    float const* __restrict__ draft, int64_t const* __restrict__ slot_ids, int64_t draft_row_stride,
    int64_t draft_pos_stride, int const* __restrict__ tokens, int const* __restrict__ prob_lens,
    float* __restrict__ residual, uint8_t* __restrict__ flags, int batch, int num_drafts, int64_t vocab, int chunks)
{
    __shared__ float s_w[kMaxDrafts];
    int const chunk = blockIdx.x;
    int const j = blockIdx.y;
    int const r = blockIdx.z;
    int const K = num_drafts;
    int const fixed_from = first_fixed(prob_lens, r, K);
    bool const fixed = j >= fixed_from;
    int const token = tokens[static_cast<int64_t>(r) * K + j];
    float const* p_base = target + static_cast<int64_t>(r) * (K + 1) * vocab;
    const int64_t srow = slot_ids != nullptr ? slot_ids[r] : static_cast<int64_t>(r);
    float const* q_base = draft + srow * draft_row_stride;
    float4 const* p4 = reinterpret_cast<float4 const*>(p_base + static_cast<int64_t>(j) * vocab);
    float4 const* q4 = reinterpret_cast<float4 const*>(q_base + static_cast<int64_t>(j) * draft_pos_stride);
    const int64_t n4 = vocab / 4;
    const int64_t base = static_cast<int64_t>(chunk) * (kChunk / 4) + threadIdx.x;
    float4 pv[kIters], qv[kIters];
#pragma unroll
    for (int it = 0; it < kIters; ++it)
    {
        const int64_t i = base + it * kThreads;
        if (i < n4)
        {
            pv[it] = p4[i];
            qv[it] = fixed ? one_hot4(4 * i, token) : q4[i];
        }
    }
    if (threadIdx.x < 32 && j > 0)
    {
        row_weights(p_base, vocab, q_base, draft_pos_stride, tokens + static_cast<int64_t>(r) * K, j, fixed_from, s_w);
    }
    __syncthreads();
    float const w = j > 0 ? s_w[j - 1] : 1.0f;
    float4* o4
        = j > 0 ? reinterpret_cast<float4*>(residual + (static_cast<int64_t>(j - 1) * batch + r) * vocab) : nullptr;
    bool pos = false, nan = false, not_dist = false;
#pragma unroll
    for (int it = 0; it < kIters; ++it)
    {
        const int64_t i = base + it * kThreads;
        if (i < n4)
        {
            const float4 q = qv[it];
            const float4 x = residual4(w, pv[it], q, pos, nan);
            not_dist |= not_distribution(q.x) | not_distribution(q.y) | not_distribution(q.z) | not_distribution(q.w);
            if (o4 != nullptr)
                o4[i] = x;
        }
    }
    int const any_pos = __syncthreads_or(pos);
    int const any_nan = __syncthreads_or(nan);
    int const any_not_dist = __syncthreads_or(not_dist);
    if (threadIdx.x == 0)
    {
        flags[(static_cast<int64_t>(r) * K + j) * chunks + chunk] = static_cast<uint8_t>(
            (any_pos ? kFlagPositive : 0) | (any_nan ? kFlagNan : 0) | (any_not_dist ? kFlagNotDistribution : 0));
    }
}

// Grid (chunks, B): the row's accepted length L and its emitted-row weights.
__global__ void __launch_bounds__(kThreads) BlockEmitKernel(float const* __restrict__ target,
    float const* __restrict__ draft, int64_t const* __restrict__ slot_ids, int64_t draft_row_stride,
    int64_t draft_pos_stride, int const* __restrict__ tokens, int const* __restrict__ prob_lens,
    float const* __restrict__ mass, uint8_t const* __restrict__ flags, int64_t const* __restrict__ seed,
    int64_t const* __restrict__ offset, float* __restrict__ weights, int* __restrict__ accepted_len, int batch,
    int num_drafts, int64_t vocab, int chunks)
{
    __shared__ float s_w[kMaxDrafts];
    __shared__ int s_len;
    __shared__ int s_use_residual;
    int const chunk = blockIdx.x;
    int const r = blockIdx.y;
    int const K = num_drafts;
    float const* p_base = target + static_cast<int64_t>(r) * (K + 1) * vocab;
    const int64_t srow = slot_ids != nullptr ? slot_ids[r] : static_cast<int64_t>(r);
    float const* q_base = draft + srow * draft_row_stride;
    int const fixed_from = first_fixed(prob_lens, r, K);
    if (threadIdx.x < 32)
    {
        int const lane = threadIdx.x;
        row_weights(p_base, vocab, q_base, draft_pos_stride, tokens + static_cast<int64_t>(r) * K, K, fixed_from, s_w);
        // Per draft position j: the OR of its chunks' flags.
        uint8_t const* row_flags = flags + static_cast<int64_t>(r) * K * chunks;
        int row_bits[kMaxDrafts];
        for (int j = 0; j < K; ++j)
        {
            int bits = 0;
            for (int c = lane; c < chunks; c += 32)
                bits |= row_flags[static_cast<int64_t>(j) * chunks + c];
            row_bits[j] = __reduce_or_sync(0xffffffffu, bits);
        }
        __syncwarp();
        if (lane == 0)
        {
            // h_i = mass_i / denom where q_{i+1} is a distribution and denom = mass_i + 1 - w_i > 0, 1 where the
            // denominator is 0, else 0 (i < K - 1); h_{K-1} = w_{K-1}. L: the largest i + 1 with u_i <= h_i (float64),
            // else 0.
            int len = 0;
            for (int i = 0; i < K; ++i)
            {
                float h = s_w[i];
                if (i < K - 1)
                {
                    bool const valid = (row_bits[i + 1] & kFlagNotDistribution) == 0;
                    float const m = mass[static_cast<int64_t>(i) * batch + r];
                    float const denom = __fsub_rn(__fadd_rn(m, 1.0f), s_w[i]);
                    h = (valid && denom > 0.0f) ? __fdiv_rn(m, denom) : ((valid && denom == 0.0f) ? 1.0f : 0.0f);
                }
                if (counter_uniform(seed[r], offset[r], static_cast<uint32_t>(i)) <= static_cast<double>(h))
                    len = i + 1;
            }
            s_len = len;
            // The emitted row's residual is usable where the bonus is not drawn, its draft row is a distribution and
            // its sum is above 0 (an entry above 0 and no NaN: every entry is a clamp_min(0) result).
            int const bits = len < K ? row_bits[len] : 0;
            s_use_residual
                = (len < K) && (bits & kFlagPositive) && !(bits & kFlagNan) && !(bits & kFlagNotDistribution);
        }
    }
    __syncthreads();
    int const len = s_len;
    bool const use_residual = s_use_residual != 0;
    float const w_prev = len == 0 ? 1.0f : s_w[len - 1];
    int const q_pos = len < K ? len : K - 1;
    bool const q_fixed = q_pos >= fixed_from;
    int const q_token = tokens[static_cast<int64_t>(r) * K + q_pos];
    float4 const* p4 = reinterpret_cast<float4 const*>(p_base + static_cast<int64_t>(len) * vocab);
    float4 const* q4 = reinterpret_cast<float4 const*>(q_base + static_cast<int64_t>(q_pos) * draft_pos_stride);
    float4* o4 = reinterpret_cast<float4*>(weights + static_cast<int64_t>(r) * vocab);
    const int64_t n4 = vocab / 4;
    const int64_t base = static_cast<int64_t>(chunk) * (kChunk / 4) + threadIdx.x;
    float4 pv[kIters], qv[kIters];
#pragma unroll
    for (int it = 0; it < kIters; ++it)
    {
        const int64_t i = base + it * kThreads;
        if (i < n4)
        {
            pv[it] = p4[i];
            if (use_residual)
                qv[it] = q_fixed ? one_hot4(4 * i, q_token) : q4[i];
        }
    }
#pragma unroll
    for (int it = 0; it < kIters; ++it)
    {
        const int64_t i = base + it * kThreads;
        if (i < n4)
        {
            float4 x = pv[it];
            if (use_residual)
            {
                bool unused_pos = false, unused_nan = false;
                x = residual4(w_prev, pv[it], qv[it], unused_pos, unused_nan);
            }
            o4[i] = x;
        }
    }
    if (chunk == 0 && threadIdx.x == 0)
        accepted_len[r] = len;
}

// The stock output layout: drafts before L, the emitted token (clamped to [0, V - 1]) at L, -1 after; counts L + 1.
__global__ void BlockAssembleKernel(int const* __restrict__ tokens, int const* __restrict__ accepted_len,
    void const* __restrict__ emitted, int emitted_is_int64, int* __restrict__ out_tokens, int* __restrict__ out_counts,
    int batch, int num_drafts, int64_t vocab)
{
    int const idx = blockIdx.x * blockDim.x + threadIdx.x;
    int const width = num_drafts + 1;
    if (idx >= batch * width)
        return;
    int const r = idx / width;
    int const i = idx - r * width;
    int const len = accepted_len[r];
    int v = -1;
    if (i < len)
    {
        v = tokens[static_cast<int64_t>(r) * num_drafts + i];
    }
    else if (i == len)
    {
        int64_t e = emitted_is_int64 ? static_cast<int64_t const*>(emitted)[r]
                                     : static_cast<int64_t>(static_cast<int const*>(emitted)[r]);
        e = e < 0 ? 0 : (e > vocab - 1 ? vocab - 1 : e);
        v = static_cast<int>(e);
    }
    out_tokens[idx] = v;
    if (i == 0)
        out_counts[r] = len + 1;
}

int chunksOf(int64_t vocab)
{
    return static_cast<int>((vocab + kChunk - 1) / kChunk);
}

static_assert(kChunk == kBlockVerifyChunk && kMaxDrafts == kBlockVerifyMaxDrafts, "the header's constants");

} // namespace

cudaError_t launchBlockResidual(float const* target, float const* draft, int64_t const* slotIds, int64_t rowStride,
    int64_t posStride, int const* tokens, int const* probLens, float* residual, uint8_t* flags, int batch,
    int numDrafts, int64_t vocab, cudaStream_t stream)
{
    int const chunks = chunksOf(vocab);
    dim3 const grid(chunks, static_cast<unsigned>(numDrafts), static_cast<unsigned>(batch));
    BlockResidualKernel<<<grid, kThreads, 0, stream>>>(target, draft, slotIds, rowStride, posStride, tokens, probLens,
        residual, flags, batch, numDrafts, vocab, chunks);
    return cudaGetLastError();
}

cudaError_t launchBlockEmit(float const* target, float const* draft, int64_t const* slotIds, int64_t rowStride,
    int64_t posStride, int const* tokens, int const* probLens, float const* mass, uint8_t const* flags,
    int64_t const* seed, int64_t const* offset, float* weights, int* acceptedLen, int batch, int numDrafts,
    int64_t vocab, cudaStream_t stream)
{
    int const chunks = chunksOf(vocab);
    dim3 const grid(chunks, static_cast<unsigned>(batch));
    BlockEmitKernel<<<grid, kThreads, 0, stream>>>(target, draft, slotIds, rowStride, posStride, tokens, probLens, mass,
        flags, seed, offset, weights, acceptedLen, batch, numDrafts, vocab, chunks);
    return cudaGetLastError();
}

cudaError_t launchBlockAssemble(int const* tokens, int const* acceptedLen, void const* emitted, bool emittedIsInt64,
    int* outTokens, int* outCounts, int batch, int numDrafts, int64_t vocab, cudaStream_t stream)
{
    int const n = batch * (numDrafts + 1);
    BlockAssembleKernel<<<(n + 127) / 128, 128, 0, stream>>>(
        tokens, acceptedLen, emitted, emittedIsInt64 ? 1 : 0, outTokens, outCounts, batch, numDrafts, vocab);
    return cudaGetLastError();
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
