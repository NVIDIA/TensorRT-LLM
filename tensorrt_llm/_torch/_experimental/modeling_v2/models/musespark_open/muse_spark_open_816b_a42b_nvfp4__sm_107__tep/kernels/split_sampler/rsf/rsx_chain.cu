/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Portions copyright (c) 2024 by FlashInfer team.
 */

// Adapted from flashinfer include/flashinfer/sampling.cuh ChainSpeculativeSampling (v0.6.18): split into a tile pass
// and a per-request finish.
// rsx_chain.cu: flashinfer 0.6.18 ChainSpeculativeSampling split into a tile-parallel pass and
// a per-request finish, with the same arithmetic. Built with flashinfer's own JIT nvcc flags (-use_fast_math -O3 ...),
// including <flashinfer/sampling.cuh> from the installed flashinfer, so BlockReduce / DeviceSamplingFromProb /
// DeterministicInclusiveSum are flashinfer's code, called with the stock template arguments.
//
// Stock kernel, one 1024-thread CTA per request b (Philox subsequence b of seed[0] / offset[0]):
//   accept loop (draw u per position, accept iff u * q_draft < p_target, stop at the first reject = pos), the
//   counting loop over pos..K-1, then over the row r = pos (bonus row when pos == K):
//   pass 1: sum = ((0 + R_0) + R_1) + ... over the ceil(d / 4096) tiles, R_i = BlockReduce.Sum<4>(relu(p - q)),
//   u = curand_uniform * sum, pass 2: aggregate = 0, per tile i: A_i = BlockReduce.Sum<4>(relu > 0 ? relu : 0);
//   if aggregate + A_i > u, the tile's deterministic inclusive scan + flag heads give the sampled id; last_valid_id
//   = the tile's max valid index; aggregate += A_i; stop once aggregate > u.
// Here: kernel 1 computes (R_i, A_i, max valid index_i) of every tile of every request in parallel (grid tiles x B;
// each CTA rebuilds pos with the stock accept loop in thread 0); kernel 2 (one CTA per request) redoes the stock
// loops and outputs, folds R_i in tile order, draws u, walks A_i in tile order to the first crossing tile and runs
// the stock DeviceSamplingFromProb on that tile alone with the stock aggregate. Same values, same order, same draws.
// q is read through the slot ids from the slot-indexed store (no [B, K, d] gather copy).
#include <flashinfer/sampling.cuh>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cstdint>
#include <cstdlib>
#include <optional>

namespace
{

using namespace flashinfer;
using namespace flashinfer::sampling;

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

constexpr uint32_t kBlock = 1024;
constexpr uint32_t kVec = 4;
using Temp = SamplingTempStorage<kBlock, SCAN_ALGO, REDUCE_ALGO>;

struct ChainArgs
{
    float const* store; // slot-indexed q store [slots, >= K, d]
    int64_t slotStride;
    int64_t stepStride;
    int64_t const* slots;    // [B]
    int32_t const* draftIds; // [B, K]
    float const* target;     // [B, K + 1, d] (dense stock target probs) or nullptr
    float const* logits;     // [B * (K + 1), d] fp32 materialized row (row-parameter path: p computed on the fly)
    uint16_t const* bf;      // BF16 source: uncapped BF16 bit patterns [shards][Rg][vloc] (nullptr: fp32 logits)
    float const* lut;        // BF16 source: [65536] the stock capped fp32 value of each pattern
    float const* fr;         // raw32: the stock-capped FP32 values in the raw gather layout (nullptr: none)
    uint32_t magicE;         // ceil(2^32 / vloc)
    int64_t const* padSlots; // BF16 src: [B] slot ids; request b's rows read +0.0 when padSlots[b] == dummy (nullptr: none)
    int64_t dummy;
    uint32_t shards;
    uint32_t Rg;
    uint32_t vloc;
    float const* rowp;       // [B * (K + 1), 8] row parameters (rsx_b1.row_params)
    uint64_t const* seed;
    uint64_t const* offset;
    int32_t* outTokens; // [B, K + 1]
    int32_t* outAcc;    // [B]
    int32_t* outEmit;   // [B]
    int32_t const* cqIds;   // compact q store [slots, cqK, 16] (nullptr: dense rows only)
    float const* cqP;       // [slots, cqK, 16]
    int32_t const* cqValid; // [slots]: 1 = the slot's q is the compact record (its dense row is stale)
    int32_t cqK;
    float* tileR;       // [B, nTiles]
    float* tileA;       // [B, nTiles]
    int32_t* tileLast;  // [B, nTiles]
    uint32_t K;
    uint32_t d;
    uint32_t nTiles;
};

//! The stock probs statement p = w >= thr ? w * scale : 0, w = __expf(__fmul_rn(l, tempInv) - maxScaled), emitted as
//! the non-ftz PTX the fusedSampling library (built without fast math) runs; this TU is -use_fast_math (flashinfer's).
__device__ __forceinline__ float pOf(float l, float const* rp)
{
    float s, d, t, w, pv;
    unsigned k;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(s) : "f"(l), "f"(rp[0]));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(s), "f"(rp[1]));
    asm("mul.rn.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(d));
    asm("ex2.approx.f32 %0, %1;" : "=f"(w) : "f"(t));
    asm("{ .reg .pred q; setp.ge.f32 q, %1, %2; selp.u32 %0, 1, 0, q; }" : "=r"(k) : "f"(w), "f"(rp[2]));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(pv) : "f"(w), "f"(rp[3]));
    return k ? pv : 0.0f;
}

//! BF16 source accessor: the materialized (capped, padding-zeroed) fp32 logit of row `row`, column `col`.
__device__ __forceinline__ bool padReq(ChainArgs const& a, uint32_t row)
{
    return a.padSlots != nullptr && a.padSlots[row / (a.K + 1)] == a.dummy;
}

__device__ __forceinline__ size_t bfOff(ChainArgs const& a, uint32_t row, uint32_t col)
{
    if (a.shards == 1)
    {
        return static_cast<size_t>(row) * a.vloc + col;
    }
    uint32_t sh = __umulhi(col, a.magicE); // floor(col / vloc) or one more
    sh = sh * a.vloc > col ? sh - 1 : sh;
    return (static_cast<size_t>(sh) * a.Rg + row) * a.vloc + (col - sh * a.vloc);
}

__device__ __forceinline__ float logitAt(ChainArgs const& a, uint32_t row, uint32_t col)
{
    if (a.bf == nullptr && a.fr == nullptr)
    {
        return a.logits[static_cast<size_t>(row) * a.d + col];
    }
    if (padReq(a, row))
    {
        return 0.0f;
    }
    if (a.fr != nullptr)
    {
        return a.fr[bfOff(a, row, col)];
    }
    return __ldg(a.lut + a.bf[bfOff(a, row, col)]);
}

__device__ __forceinline__ float4 logit4(ChainArgs const& a, uint32_t row, uint32_t col)
{
    if (a.bf == nullptr && a.fr == nullptr)
    {
        return *reinterpret_cast<float4 const*>(a.logits + static_cast<size_t>(row) * a.d + col);
    }
    if (padReq(a, row))
    {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (a.fr != nullptr)
    {
        return *reinterpret_cast<float4 const*>(a.fr + bfOff(a, row, col));
    }
    uint2 const raw = *reinterpret_cast<uint2 const*>(a.bf + bfOff(a, row, col));
    return make_float4(__ldg(a.lut + (raw.x & 0xffffu)), __ldg(a.lut + (raw.x >> 16)), __ldg(a.lut + (raw.y & 0xffffu)),
        __ldg(a.lut + (raw.y >> 16)));
}

template <bool B1>
__device__ __forceinline__ float targetAt(ChainArgs const& a, uint32_t row, uint32_t id)
{
    if constexpr (B1)
    {
        return pOf(logitAt(a, row, id), a.rowp + row * 8);
    }
    else
    {
        return a.target[row * a.d + id];
    }
}

__device__ __forceinline__ float const* qRow(ChainArgs const& a, uint32_t b, uint32_t i)
{
    return a.store + a.slots[b] * a.slotStride + static_cast<int64_t>(i) * a.stepStride;
}

//! q of request b, draft position i, vocabulary id col: the dense row's word, or the compact q record's lane whose id
//! is col (the dense row the record stands for holds 0 elsewhere; candidate ids are distinct).
__device__ __forceinline__ bool cqOn(ChainArgs const& a, uint32_t b)
{
    return a.cqValid != nullptr && a.cqValid[a.slots[b]] != 0;
}

//! The 16 (id, p) lanes of request b's record at position i, as 4 + 4 vector loads (records are 64-byte aligned rows).
__device__ __forceinline__ void loadRec(ChainArgs const& a, uint32_t b, uint32_t i, int (&ids)[16], float (&ps)[16])
{
    int64_t const base = (a.slots[b] * a.cqK + i) * 16;
    int4 const* ip = reinterpret_cast<int4 const*>(a.cqIds + base);
    float4 const* pp = reinterpret_cast<float4 const*>(a.cqP + base);
#pragma unroll
    for (int v = 0; v < 4; ++v)
    {
        int4 const iv = ip[v];
        float4 const pv = pp[v];
        ids[4 * v] = iv.x;
        ids[4 * v + 1] = iv.y;
        ids[4 * v + 2] = iv.z;
        ids[4 * v + 3] = iv.w;
        ps[4 * v] = pv.x;
        ps[4 * v + 1] = pv.y;
        ps[4 * v + 2] = pv.z;
        ps[4 * v + 3] = pv.w;
    }
}

__device__ __forceinline__ float qAt(ChainArgs const& a, uint32_t b, uint32_t i, int64_t col)
{
    if (cqOn(a, b))
    {
        int ids[16];
        float ps[16];
        loadRec(a, b, i, ids, ps);
        float q = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k)
        {
            if (ids[k] == col)
            {
                q = ps[k];
            }
        }
        return q;
    }
    return qRow(a, b, i)[col];
}

//! The stock accept loop: returns pos; writes the accepted draft ids when `write`.
template <bool B1>
__device__ __forceinline__ uint32_t acceptLoop(ChainArgs const& a, uint32_t b, curandStatePhilox4_32_10_t* st, bool write)
{
    uint32_t const K = a.K;
    uint32_t pos = K;
    for (uint32_t i = 0; i < K; ++i)
    {
        int32_t draft_id = a.draftIds[b * K + i];
        float q = targetAt<B1>(a, b * (K + 1) + i, static_cast<uint32_t>(draft_id)), p = qAt(a, b, i, draft_id);
        float u = curand_uniform(st);
        // Exact-acceptance edge rule: min(1, q / p) == 1 when the target q >= the draft p > 0. The stock test u * p < q
        // rejects there when curand_uniform returns 1.0 (its range is (0, 1]) or u * p rounds up to q; that rejection has an
        // empty residual relu(q - p) and the stock finish emits last_valid_id = -1 (out-of-vocab). Only that edge changes.
        if (u * p < q || (q >= p && p > 0.0f))
        {
            if (write)
            {
                a.outTokens[b * (K + 1) + i] = draft_id;
            }
        }
        else
        {
            pos = i;
            break;
        }
    }
    return pos;
}

template <bool B1>
__device__ __forceinline__ uint32_t countLoop(ChainArgs const& a, uint32_t b, uint32_t pos, curandStatePhilox4_32_10_t* st)
{
    uint32_t const K = a.K;
    uint32_t accepted = pos;
    for (uint32_t i = pos; i < K; ++i)
    {
        int draft_id = a.draftIds[b * K + i];
        float q = targetAt<B1>(a, b * (K + 1) + i, static_cast<uint32_t>(draft_id)), p = qAt(a, b, i, draft_id);
        float u = curand_uniform(st);
        if (u * p < q || (q >= p && p > 0.0f))  // exact-acceptance edge rule, as acceptLoop
        {
            ++accepted;
        }
    }
    return accepted;
}

template <bool B1>
__device__ __forceinline__ void loadTile(
    ChainArgs const& a, uint32_t b, uint32_t pos, uint32_t i, vec_t<float, kVec>& q_vec, vec_t<float, kVec>& p_vec)
{
    uint32_t const tx = threadIdx.x;
    q_vec.fill(0);
    p_vec.fill(0);
    if ((i * kBlock + tx) * kVec < a.d)
    {
        if constexpr (B1)
        {
            uint32_t const row = b * (a.K + 1) + pos;
            float4 const l4 = logit4(a, row, i * kBlock * kVec + tx * kVec);
            float const* rp = a.rowp + row * 8;
            q_vec[0] = pOf(l4.x, rp);
            q_vec[1] = pOf(l4.y, rp);
            q_vec[2] = pOf(l4.z, rp);
            q_vec[3] = pOf(l4.w, rp);
        }
        else
        {
            q_vec.cast_load(a.target + (b * (a.K + 1) + pos) * a.d + i * kBlock * kVec + tx * kVec);
        }
        if (pos != a.K)
        {
            if (cqOn(a, b))
            {
                // compact q record: one pass over the 16
                // lanes per thread instead of qAt per element. Same values: lane k ascending, a later match overwrites (qAt's
                // last-match rule); the rest of the dense row the record stands for is 0 (p_vec.fill above).
                int ids[16];
                float ps[16];
                loadRec(a, b, pos, ids, ps);
                uint32_t const c0 = i * kBlock * kVec + tx * kVec;
#pragma unroll
                for (int k = 0; k < 16; ++k)
                {
                    uint32_t const off = static_cast<uint32_t>(ids[k]) - c0;
                    float const v = ps[k];
#pragma unroll
                    for (uint32_t j = 0; j < kVec; ++j)
                    {
                        if (off == j)
                        {
                            p_vec[j] = v;
                        }
                    }
                }
            }
            else
            {
                p_vec.cast_load(qRow(a, b, pos) + i * kBlock * kVec + tx * kVec);
            }
        }
    }
}

template <bool B1>
__global__ __launch_bounds__(kBlock) void chainTilesKernel(ChainArgs a)
{
    pdlEnter();
    __shared__ Temp temp;
    __shared__ uint32_t sPos;
    uint32_t const i = blockIdx.x;
    uint32_t const b = blockIdx.y;
    uint32_t const tx = threadIdx.x;
    if (tx == 0)
    {
        curandStatePhilox4_32_10_t st;
        curand_init(a.seed[0], b, a.offset[0], &st);
        sPos = acceptLoop<B1>(a, b, &st, false);
    }
    __syncthreads();
    uint32_t const pos = sPos;
    vec_t<float, kVec> q_vec, p_vec;
    loadTile<B1>(a, b, pos, i, q_vec, p_vec);
    float relu_q_minus_p[kVec];
#pragma unroll
    for (uint32_t j = 0; j < kVec; ++j)
    {
        relu_q_minus_p[j] = max(q_vec[j] - p_vec[j], 0.0f);
    }
    // Pass-1 term (stock: sum_relu_q_minus_p += ...Sum<VEC_SIZE>(relu_q_minus_p)).
    float const r = BlockReduce<float, kBlock, REDUCE_ALGO>(temp.block_prim.reduce).Sum<kVec>(relu_q_minus_p);
    __syncthreads();
    // Pass-2 term (stock DeviceSamplingFromProb: aggregate_local over pred(x) ? x : 0, x > 0).
    float filtered[kVec];
    int valid_index[kVec];
#pragma unroll
    for (uint32_t j = 0; j < kVec; ++j)
    {
        float const x = relu_q_minus_p[j];
        filtered[j] = (x > 0) ? x : 0;
        bool const valid = (x > 0) && (i * kBlock + tx) * kVec + j < a.d;
        valid_index[j] = valid ? static_cast<int>((i * kBlock + tx) * kVec + j) : -1;
    }
    float const agg = BlockReduce<float, kBlock, REDUCE_ALGO>(temp.block_prim.reduce).template Sum<kVec>(filtered);
    __syncthreads();
    int const maxValid
        = BlockReduce<int, kBlock, REDUCE_ALGO>(temp.block_prim.reduce_int).Reduce(valid_index, MaxReduceOp{});
    if (tx == 0)
    {
        a.tileR[b * a.nTiles + i] = r;
        a.tileA[b * a.nTiles + i] = agg;
        a.tileLast[b * a.nTiles + i] = maxValid;
    }
}

template <bool B1>
__global__ __launch_bounds__(kBlock) void chainFinishKernel(ChainArgs a)
{
    pdlEnter();
    __shared__ Temp temp;
    __shared__ int sCross;
    __shared__ float sAggregate;
    __shared__ int sFallback;
    uint32_t const b = blockIdx.x;
    uint32_t const tx = threadIdx.x;
    uint32_t const K = a.K;
    uint32_t const d = a.d;

    curandStatePhilox4_32_10_t curand_state;
    curand_init(a.seed[0], b, a.offset[0], &curand_state);
    uint32_t pos = acceptLoop<B1>(a, b, &curand_state, true);
    uint32_t const emitted_token_num = pos;
    uint32_t const accepted_token_num = countLoop<B1>(a, b, pos, &curand_state);
    if (tx == 0)
    {
        a.outAcc[b] += accepted_token_num;
        a.outEmit[b] += emitted_token_num;
        float sum_relu_q_minus_p = 0;
        for (uint32_t i = 0; i < a.nTiles; ++i)
        {
            sum_relu_q_minus_p += a.tileR[b * a.nTiles + i];
        }
        temp.block_aggregate.value = sum_relu_q_minus_p;
    }
    temp.sampled_id = d;
    __syncthreads();
    float const sum_relu_q_minus_p = temp.block_aggregate.value;
    float const u = curand_uniform(&curand_state) * sum_relu_q_minus_p;
    if (tx == 0)
    {
        float aggregate = 0;
        int cross = -1;
        int fallback = -1;
        for (uint32_t i = 0; i < a.nTiles; ++i)
        {
            float const local = a.tileA[b * a.nTiles + i];
            if (aggregate + local > u)
            {
                cross = static_cast<int>(i);
                break;
            }
            int const lv = a.tileLast[b * a.nTiles + i];
            if (lv != -1 && lv < static_cast<int>(d))
            {
                fallback = lv;
            }
            aggregate += local;
        }
        sCross = cross;
        sAggregate = aggregate;
        sFallback = fallback;
    }
    __syncthreads();
    int const cross = sCross;
    if (cross >= 0)
    {
        temp.last_valid_id = sFallback;
        __syncthreads();
        float aggregate_relu_q_minus_p = sAggregate;
        vec_t<float, kVec> q_vec, p_vec;
        loadTile<B1>(a, b, pos, static_cast<uint32_t>(cross), q_vec, p_vec);
        vec_t<float, kVec> relu_q_minus_p_vec;
#pragma unroll
        for (uint32_t j = 0; j < kVec; ++j)
        {
            relu_q_minus_p_vec[j] = max(q_vec[j] - p_vec[j], 0.0f);
        }
        DeviceSamplingFromProb<kVec, kBlock, SCAN_ALGO, REDUCE_ALGO, true>(
            static_cast<uint32_t>(cross), d, [&](float x) { return x > 0; }, u, relu_q_minus_p_vec,
            aggregate_relu_q_minus_p, &temp);
    }
    else if (tx == 0)
    {
        temp.last_valid_id = sFallback;
    }
    __syncthreads();
    int sampled_id = temp.sampled_id;
    if (sampled_id == static_cast<int>(d))
    {
        sampled_id = temp.last_valid_id;
    }
    // Exact-acceptance edge rule, empty residual at a draft position (no index with relu(q - p) > 0): q <= p everywhere
    // and both are
    // distributions, so q == p up to rounding and the exact acceptance probability of the draft is 1 -> emit the draft
    // token (a finite, positive target probability at it is required, so a NaN / zero target row still surfaces as -1).
    if (sampled_id < 0 && pos < K)
    {
        int32_t const draft_id = a.draftIds[b * K + pos];
        if (draft_id >= 0 && static_cast<uint32_t>(draft_id) < d)
        {
            float const qd = targetAt<B1>(a, b * (K + 1) + pos, static_cast<uint32_t>(draft_id));
            if (qd > 0.0f && qd <= 1.0f)
            {
                sampled_id = draft_id;
            }
        }
    }
    if (tx == 0)
    {
        a.outTokens[b * (K + 1) + pos] = sampled_id;
        for (uint32_t k = pos + 1; k < K + 1; ++k)
        {
            a.outTokens[b * (K + 1) + k] = -1;
        }
    }
}

template <bool B1>
void launchChain(ChainArgs const& a, int64_t B, uint32_t nTiles)
{
    auto stream = at::cuda::getCurrentCUDAStream();
    rsxLaunch(chainTilesKernel<B1>, dim3(dim3(nTiles, static_cast<unsigned>(B))), dim3(kBlock), stream, a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    rsxLaunch(chainFinishKernel<B1>, dim3(dim3(static_cast<unsigned>(B))), dim3(kBlock), stream, a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void chainTp(at::Tensor const& store, at::Tensor const& slots, at::Tensor const& draftIds, at::Tensor const& target,
    at::Tensor const& seed, at::Tensor const& offset, at::Tensor& outTokens, at::Tensor& outAcc, at::Tensor& outEmit)
{
    TORCH_CHECK(store.is_cuda() && store.scalar_type() == at::kFloat && store.dim() == 3 && store.stride(2) == 1);
    TORCH_CHECK(target.is_cuda() && target.scalar_type() == at::kFloat && target.dim() == 3 && target.is_contiguous());
    int64_t const B = target.size(0);
    int64_t const K = target.size(1) - 1;
    int64_t const d = target.size(2);
    TORCH_CHECK(store.size(1) >= K && store.size(2) >= d && d % kVec == 0);
    TORCH_CHECK(slots.scalar_type() == at::kLong && slots.is_contiguous() && slots.numel() >= B);
    TORCH_CHECK(draftIds.scalar_type() == at::kInt && draftIds.is_contiguous() && draftIds.size(0) == B
        && draftIds.size(1) == K);
    TORCH_CHECK(seed.scalar_type() == at::kLong && offset.scalar_type() == at::kLong);
    TORCH_CHECK(outTokens.scalar_type() == at::kInt && outTokens.is_contiguous() && outTokens.size(0) == B
        && outTokens.size(1) == K + 1);
    TORCH_CHECK(outAcc.scalar_type() == at::kInt && outEmit.scalar_type() == at::kInt);
    at::cuda::CUDAGuard guard(target.device());
    uint32_t const nTiles = static_cast<uint32_t>((d + kBlock * kVec - 1) / (kBlock * kVec));
    auto const fo = target.options();
    auto tileR = at::empty({B, nTiles}, fo);
    auto tileA = at::empty({B, nTiles}, fo);
    auto tileLast = at::empty({B, nTiles}, fo.dtype(at::kInt));
    ChainArgs a;
    a.store = store.data_ptr<float>();
    a.slotStride = store.stride(0);
    a.stepStride = store.stride(1);
    a.slots = slots.data_ptr<int64_t>();
    a.draftIds = draftIds.data_ptr<int32_t>();
    a.target = target.data_ptr<float>();
    a.cqIds = nullptr;
    a.cqP = nullptr;
    a.cqValid = nullptr;
    a.cqK = 0;
    a.seed = reinterpret_cast<uint64_t const*>(seed.data_ptr<int64_t>());
    a.offset = reinterpret_cast<uint64_t const*>(offset.data_ptr<int64_t>());
    a.outTokens = outTokens.data_ptr<int32_t>();
    a.outAcc = outAcc.data_ptr<int32_t>();
    a.outEmit = outEmit.data_ptr<int32_t>();
    a.tileR = tileR.data_ptr<float>();
    a.tileA = tileA.data_ptr<float>();
    a.tileLast = tileLast.data_ptr<int32_t>();
    a.K = static_cast<uint32_t>(K);
    a.d = static_cast<uint32_t>(d);
    a.nTiles = nTiles;
    a.logits = nullptr;
    a.bf = nullptr;
    a.lut = nullptr;
    a.fr = nullptr;
    a.magicE = 0;
    a.padSlots = nullptr;
    a.dummy = -1;
    a.shards = 1;
    a.Rg = 0;
    a.vloc = 0;
    a.rowp = nullptr;
    launchChain<false>(a, B, nTiles);
}

//! Row-parameter path: the same chain with the target probabilities computed on the fly from the materialized row and
//! the
//! rsx_b1.row_params parameters (no dense [B, K + 1, d] target tensor).
//! src: fp32 logits [B * (K + 1), d] (bf == nullptr) or the BF16 source (a.bf / lut / shards / Rg / vloc / pad set).
void chainB1Common(ChainArgs a, at::Tensor const& store, at::Tensor const& slots, at::Tensor const& draftIds,
    at::TensorOptions fo, int64_t d, at::Tensor const& rowp, at::Tensor const& seed, at::Tensor const& offset,
    at::Tensor& outTokens, at::Tensor& outAcc, at::Tensor& outEmit, std::optional<at::Tensor> const& cqIds,
    std::optional<at::Tensor> const& cqP, std::optional<at::Tensor> const& cqValid)
{
    int64_t const B = draftIds.size(0);
    int64_t const K = draftIds.size(1);
    TORCH_CHECK(rowp.scalar_type() == at::kFloat && rowp.is_contiguous() && rowp.size(0) >= B * (K + 1)
        && rowp.size(1) == 8);
    TORCH_CHECK(d % kVec == 0);
    TORCH_CHECK(store.is_cuda() && store.scalar_type() == at::kFloat && store.dim() == 3 && store.stride(2) == 1
        && store.size(1) >= K && store.size(2) >= d);
    TORCH_CHECK(slots.scalar_type() == at::kLong && slots.is_contiguous() && slots.numel() >= B);
    TORCH_CHECK(draftIds.scalar_type() == at::kInt && draftIds.is_contiguous());
    TORCH_CHECK(outTokens.scalar_type() == at::kInt && outTokens.is_contiguous() && outTokens.size(0) == B
        && outTokens.size(1) == K + 1);
    uint32_t const nTiles = static_cast<uint32_t>((d + kBlock * kVec - 1) / (kBlock * kVec));
    auto tileR = at::empty({B, nTiles}, fo);
    auto tileA = at::empty({B, nTiles}, fo);
    auto tileLast = at::empty({B, nTiles}, fo.dtype(at::kInt));
    a.store = store.data_ptr<float>();
    a.slotStride = store.stride(0);
    a.stepStride = store.stride(1);
    a.slots = slots.data_ptr<int64_t>();
    a.draftIds = draftIds.data_ptr<int32_t>();
    a.target = nullptr;
    a.cqIds = nullptr;
    a.cqP = nullptr;
    a.cqValid = nullptr;
    a.cqK = 0;
    if (cqIds.has_value())
    {
        TORCH_CHECK(cqP.has_value() && cqValid.has_value(), "cq_ids, cq_p and cq_valid go together");
        auto const& ci = cqIds.value();
        auto const& cp = cqP.value();
        auto const& cv = cqValid.value();
        TORCH_CHECK(ci.scalar_type() == at::kInt && ci.is_contiguous() && ci.dim() == 3 && ci.size(2) == 16
            && ci.size(1) >= K && ci.size(0) == store.size(0));
        TORCH_CHECK(cp.scalar_type() == at::kFloat && cp.is_contiguous() && cp.sizes() == ci.sizes());
        TORCH_CHECK(cv.scalar_type() == at::kInt && cv.is_contiguous() && cv.dim() == 1 && cv.size(0) == store.size(0));
        TORCH_CHECK(reinterpret_cast<uintptr_t>(ci.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(cp.data_ptr()) % 16 == 0,
            "compact q records must be 16-byte aligned (vector lane loads)");
        a.cqIds = ci.data_ptr<int32_t>();
        a.cqP = cp.data_ptr<float>();
        a.cqValid = cv.data_ptr<int32_t>();
        a.cqK = static_cast<int32_t>(ci.size(1));
    }
    a.rowp = rowp.data_ptr<float>();
    a.seed = reinterpret_cast<uint64_t const*>(seed.data_ptr<int64_t>());
    a.offset = reinterpret_cast<uint64_t const*>(offset.data_ptr<int64_t>());
    a.outTokens = outTokens.data_ptr<int32_t>();
    a.outAcc = outAcc.data_ptr<int32_t>();
    a.outEmit = outEmit.data_ptr<int32_t>();
    a.tileR = tileR.data_ptr<float>();
    a.tileA = tileA.data_ptr<float>();
    a.tileLast = tileLast.data_ptr<int32_t>();
    a.K = static_cast<uint32_t>(K);
    a.d = static_cast<uint32_t>(d);
    a.nTiles = nTiles;
    launchChain<true>(a, B, nTiles);
}

void chainB1(at::Tensor const& store, at::Tensor const& slots, at::Tensor const& draftIds, at::Tensor const& logits,
    at::Tensor const& rowp, at::Tensor const& seed, at::Tensor const& offset, at::Tensor& outTokens, at::Tensor& outAcc,
    at::Tensor& outEmit, std::optional<at::Tensor> const& cqIds, std::optional<at::Tensor> const& cqP,
    std::optional<at::Tensor> const& cqValid)
{
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.dim() == 2 && logits.is_contiguous());
    TORCH_CHECK(logits.size(0) == draftIds.size(0) * (draftIds.size(1) + 1) && rowp.size(0) == logits.size(0));
    at::cuda::CUDAGuard guard(logits.device());
    ChainArgs a;
    a.logits = logits.data_ptr<float>();
    a.bf = nullptr;
    a.lut = nullptr;
    a.fr = nullptr;
    a.magicE = 0;
    a.padSlots = nullptr;
    a.dummy = -1;
    a.shards = 1;
    a.Rg = 0;
    a.vloc = 0;
    chainB1Common(a, store, slots, draftIds, logits.options(), logits.size(1), rowp, seed, offset, outTokens, outAcc,
        outEmit, cqIds, cqP, cqValid);
}

//! chain_b1 reading the uncapped BF16 source through the exact cap LUT (rsx_b1.row_params_bf's layout and padding).
void chainB1Bf(at::Tensor const& store, at::Tensor const& slots, at::Tensor const& draftIds, at::Tensor const& bf,
    at::Tensor const& lut, int64_t shards, std::optional<at::Tensor> const& padSlots, int64_t dummy, at::Tensor const& rowp,
    at::Tensor const& seed, at::Tensor const& offset, at::Tensor& outTokens, at::Tensor& outAcc, at::Tensor& outEmit,
    std::optional<at::Tensor> const& cqIds, std::optional<at::Tensor> const& cqP, std::optional<at::Tensor> const& cqValid)
{
    TORCH_CHECK(bf.is_cuda() && bf.dim() == 2 && bf.is_contiguous());
    TORCH_CHECK(shards >= 1 && bf.size(0) % shards == 0 && bf.size(1) % kVec == 0);
    int64_t const B = draftIds.size(0);
    int64_t const K = draftIds.size(1);
    TORCH_CHECK(bf.size(0) / shards >= B * (K + 1), "rows");
    at::cuda::CUDAGuard guard(bf.device());
    ChainArgs a;
    a.logits = nullptr;
    a.bf = nullptr;
    a.lut = nullptr;
    a.fr = nullptr;
    if (bf.scalar_type() == at::kFloat)
    {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(bf.data_ptr()) % 16 == 0, "fp32 source must be 16-byte aligned");
        a.fr = bf.data_ptr<float>(); // raw-gather source: the stock-capped values (lut unused)
    }
    else
    {
        TORCH_CHECK(bf.scalar_type() == at::kBFloat16, "source must be BF16 or FP32 (raw32)");
        TORCH_CHECK(lut.is_cuda() && lut.scalar_type() == at::kFloat && lut.numel() == 65536 && lut.is_contiguous());
        TORCH_CHECK(reinterpret_cast<uintptr_t>(bf.data_ptr()) % 8 == 0);
        a.bf = reinterpret_cast<uint16_t const*>(bf.data_ptr());
        a.lut = lut.data_ptr<float>();
    }
    a.shards = static_cast<uint32_t>(shards);
    a.Rg = static_cast<uint32_t>(bf.size(0) / shards);
    a.vloc = static_cast<uint32_t>(bf.size(1));
    a.magicE = static_cast<uint32_t>(((uint64_t{1} << 32) + a.vloc - 1) / a.vloc);
    a.padSlots = nullptr;
    a.dummy = -1;
    if (padSlots.has_value() && padSlots->defined())
    {
        TORCH_CHECK(padSlots->scalar_type() == at::kLong && padSlots->is_contiguous() && padSlots->numel() >= B);
        a.padSlots = padSlots->data_ptr<int64_t>();
        a.dummy = dummy;
    }
    chainB1Common(a, store, slots, draftIds, at::TensorOptions().dtype(at::kFloat).device(bf.device()), shards * bf.size(1),
        rowp, seed, offset, outTokens, outAcc,
        outEmit, cqIds, cqP, cqValid);
}

__global__ void densePtxKernel(float const* logits, float const* rowp, float* out, int V)
{
    int const r = blockIdx.y;
    float const* rp = rowp + r * 8;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
    {
        out[static_cast<size_t>(r) * V + i] = pOf(logits[static_cast<size_t>(r) * V + i], rp);
    }
}

at::Tensor densePtx(at::Tensor const& logits, at::Tensor const& rowp)
{
    int const R = static_cast<int>(logits.size(0));
    int const V = static_cast<int>(logits.size(1));
    auto out = at::empty_like(logits);
    densePtxKernel<<<dim3(64, R), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        logits.data_ptr<float>(), rowp.data_ptr<float>(), out.data_ptr<float>(), V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

} // namespace

TORCH_LIBRARY(rsx_chain, m)
{
    m.def(
        "chain_tp(Tensor store, Tensor slots, Tensor draft_ids, Tensor target, Tensor seed, Tensor offset, "
        "Tensor(a!) out_tokens, Tensor(b!) out_acc, Tensor(c!) out_emit) -> ()");
    m.def(
        "chain_b1(Tensor store, Tensor slots, Tensor draft_ids, Tensor logits, Tensor rowp, Tensor seed, Tensor offset, "
        "Tensor(a!) out_tokens, Tensor(b!) out_acc, Tensor(c!) out_emit, Tensor? cq_ids=None, Tensor? cq_p=None, "
        "Tensor? cq_valid=None) -> ()");
    m.def(
        "chain_b1_bf(Tensor store, Tensor slots, Tensor draft_ids, Tensor bf, Tensor lut, int shards, Tensor? pad_slots, "
        "int dummy, Tensor rowp, Tensor seed, Tensor offset, Tensor(a!) out_tokens, Tensor(b!) out_acc, "
        "Tensor(c!) out_emit, Tensor? cq_ids=None, Tensor? cq_p=None, Tensor? cq_valid=None) -> ()");
    m.def("dense_ptx(Tensor logits, Tensor rowp) -> Tensor");
}

TORCH_LIBRARY_IMPL(rsx_chain, CUDA, m)
{
    m.impl("chain_tp", &chainTp);
    m.impl("chain_b1", &chainB1);
    m.impl("chain_b1_bf", &chainB1Bf);
    m.impl("dense_ptx", &densePtx);
}
