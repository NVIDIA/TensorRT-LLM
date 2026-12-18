/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Portions copyright (c) 2023-2025 by FlashInfer team.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The slot-indexed ChainSpeculativeSampling (../rs_slot_chain.cu, itself flashinfer 0.6.18's kernel with the draft
 * row read through slot_ids) with the vocabulary split over several CTAs per request (TRTLLM_RS_CHAIN_SPLIT=1,
 * chain.py). Bit for bit the single-CTA kernel's outputs:
 *
 * The single-CTA kernel, per request (one CTA of BLOCK_THREADS, VEC_SIZE floats per thread per chunk):
 *   1. the accept walk (draft positions, one curand_uniform each, then one per remaining position);
 *   2. pass A: for every chunk i of BLOCK_THREADS * VEC_SIZE vocabulary entries, c_i = BlockReduce::Sum of
 *      relu(target - draft) of the rejected position's rows; thread 0 keeps s = ((c_0 + c_1) + c_2) + ...;
 *   3. u = curand_uniform * s;
 *   4. pass B: for chunk i = 0, 1, ...: DeviceSamplingFromProb (the same BlockReduce of the same values: c_i again;
 *      if a + c_i > u the chunk's inclusive scan picks the index; the chunk's largest valid index becomes
 *      last_valid_id; a += c_i) and stop once a > u.
 * Pass B adds the same c_i in the same order as pass A, so the chunk where it stops is the first i with
 * a_i + c_i > u, a_i the pass-A prefix: everything pass B needs except that chunk's scan is in pass A's partials.
 *
 * Here, one launch of grid (requests, splits): every CTA replays the accept walk (to learn the rejected position;
 * nothing written) and computes c_i -- the identical BlockReduce on the identical per-thread values -- for its
 * share of the chunks; the last CTA of a request to publish (an arrival
 * counter it resets) finishes the request: the accept walk as the stock kernel runs it (its writes), s summed by
 * thread 0 in chunk order, the same u, the stop chunk and the prefix a found from the partials with the same float
 * operations, last_valid_id as pass B would have left it, then DeviceSamplingFromProb on the stop chunk alone. Only one
 * case cannot be reproduced: no chunk has a valid entry (a residual with no mass), where the stock kernel reads its
 * uninitialized last_valid_id; this kernel emits -1 there (rs_guard then replaces it by the position's draft token, as
 * it does any out-of-range id).
 *
 * Built through flashinfer's JIT spec (its sampling module's nvcc flags), like rs_slot_chain.cu.
 */
#include <flashinfer/sampling.cuh>

#include "tvm_ffi_utils.h"

namespace tllm_rs_chain_split
{

using namespace flashinfer;
using namespace flashinfer::sampling;

//! Draft positions the accept walk prefetches (more: the stock statement order with its dependent loads).
constexpr uint32_t kWalkMax = 16;

//! The stock kernel's accept walk (``out_ids`` null: nothing written). Every draft id, target and draft probability
//! the stock walk reads -- its second loop reads every position from the rejected one on, so it reads all of them --
//! is loaded first, all at once (the stock loop's loads depend on the previous position's decision: ~2 round trips
//! per position); then the stock decisions and curand draws in the stock order on the loaded values.
template <typename DType, typename IdType>
__device__ __forceinline__ uint32_t accept_walk(DType* draft_probs, IdType* draft_token_ids, DType* target_probs,
    IdType* out_ids, uint32_t row_idx, uint32_t num_speculative_tokens, uint32_t d,
    curandStatePhilox4_32_10_t* curand_state, uint32_t* accepted_out)
{
    uint32_t pos = num_speculative_tokens;
    uint32_t accepted_token_num;
    if (num_speculative_tokens <= kWalkMax)
    {
        IdType ids[kWalkMax];
        float qs[kWalkMax], ps[kWalkMax];
#pragma unroll
        for (uint32_t i = 0; i < kWalkMax; ++i)
        {
            if (i < num_speculative_tokens)
            {
                ids[i] = draft_token_ids[row_idx * num_speculative_tokens + i];
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < kWalkMax; ++i)
        {
            if (i < num_speculative_tokens)
            {
                qs[i] = target_probs[(row_idx * (num_speculative_tokens + 1) + i) * d + ids[i]];
                ps[i] = draft_probs[i * d + ids[i]];
            }
        }
        for (uint32_t i = 0; i < num_speculative_tokens; ++i)
        {
            IdType draft_id = ids[i];
            float q = qs[i], p = ps[i];
            float u = curand_uniform(curand_state);
            if (u * p < q)
            {
                if (out_ids != nullptr)
                {
                    out_ids[row_idx * (num_speculative_tokens + 1) + i] = draft_id;
                }
            }
            else
            {
                pos = i;
                break;
            }
        }
        accepted_token_num = pos;
        for (uint32_t i = pos; i < num_speculative_tokens; ++i)
        {
            float q = qs[i], p = ps[i];
            float u = curand_uniform(curand_state);
            if (u * p < q)
            {
                ++accepted_token_num;
            }
        }
    }
    else
    {
        for (uint32_t i = 0; i < num_speculative_tokens; ++i)
        {
            IdType draft_id = draft_token_ids[row_idx * num_speculative_tokens + i];
            float q = target_probs[(row_idx * (num_speculative_tokens + 1) + i) * d + draft_id],
                  p = draft_probs[i * d + draft_id];
            float u = curand_uniform(curand_state);
            if (u * p < q)
            {
                if (out_ids != nullptr)
                {
                    out_ids[row_idx * (num_speculative_tokens + 1) + i] = draft_id;
                }
            }
            else
            {
                pos = i;
                break;
            }
        }
        accepted_token_num = pos;
        for (uint32_t i = pos; i < num_speculative_tokens; ++i)
        {
            int draft_id = draft_token_ids[row_idx * num_speculative_tokens + i];
            float q = target_probs[(row_idx * (num_speculative_tokens + 1) + i) * d + draft_id],
                  p = draft_probs[i * d + draft_id];
            float u = curand_uniform(curand_state);
            if (u * p < q)
            {
                ++accepted_token_num;
            }
        }
    }
    *accepted_out = accepted_token_num;
    return pos;
}

template <uint32_t VEC_SIZE, uint32_t BLOCK_THREADS, typename DType>
__device__ __forceinline__ void load_relu(DType* target_probs, DType* draft_probs, uint32_t row_idx, uint32_t pos,
    uint32_t num_speculative_tokens, uint32_t d, uint32_t i, uint32_t tx, vec_t<float, VEC_SIZE>& relu)
{
    vec_t<float, VEC_SIZE> q_vec, p_vec;
    q_vec.fill(0);
    p_vec.fill(0);
    if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d)
    {
        q_vec.cast_load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * d + i * BLOCK_THREADS * VEC_SIZE
            + tx * VEC_SIZE);
        if (pos != num_speculative_tokens)
        {
            p_vec.cast_load(draft_probs + pos * d + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
        }
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j)
    {
        relu[j] = max(q_vec[j] - p_vec[j], 0.0f);
    }
}

//! Chunks one CTA covers at most (their loads are all issued before the first reduction).
constexpr uint32_t kMaxChunksPerCta = 8;
//! Vocabulary chunks of one request at most (the finishing CTA stages its request's partials in shared memory).
constexpr uint32_t kMaxChunks = 128;

//! One launch, grid (requests, splits): CTA (b, c) replays the accept walk, computes pass A's chunk sums and largest
//! for its chunks and publishes them; the last CTA of request b to arrive (``counters[b]``, reset by it) finishes
//! the request: the stock walk's writes, s summed by thread 0 in chunk order, u, the stop chunk and its prefix from
//! the partials, DeviceSamplingFromProb on the stop chunk alone (last_valid_id as pass B leaves it, when needed).
template <uint32_t BLOCK_THREADS, BlockScanAlgorithm SCAN_ALGORITHM, BlockReduceAlgorithm REDUCE_ALGORITHM,
    uint32_t VEC_SIZE, bool DETERMINISTIC, typename DType, typename IdType>
__global__ FLASHINFER_SAMPLING_LAUNCH_BOUNDS(BLOCK_THREADS) void rs_chain_split_kernel(DType* draft_slot_probs,
    int64_t const* slot_ids, uint64_t slot_stride, IdType* draft_token_ids, DType* target_probs, float* part_sum,
    int* counters, IdType* output_token_ids, IdType* output_accepted_token_num, IdType* output_emitted_draft_token_num,
    uint32_t num_speculative_tokens, uint32_t d, uint32_t chunks_per_cta, uint64_t* seed_arr, uint64_t seed_val,
    uint64_t* offset_arr, uint64_t offset_val)
{
    const uint32_t row_idx = blockIdx.x, tx = threadIdx.x;
    DType* draft_probs = draft_slot_probs + static_cast<uint64_t>(slot_ids[row_idx]) * slot_stride;
    uint64_t philox_seed = seed_arr ? seed_arr[0] : seed_val;
    uint64_t philox_offset = offset_arr ? offset_arr[0] : offset_val;
    curandStatePhilox4_32_10_t curand_state;
    curand_init(philox_seed, row_idx, philox_offset, &curand_state);

    extern __shared__ __align__(alignof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
        uint8_t smem_sampling[];
    auto& temp_storage
        = reinterpret_cast<SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(smem_sampling);
    __shared__ float s_sums[kMaxChunks];
    __shared__ int s_stop;
    __shared__ float s_aggregate;
    __shared__ bool s_last;

    uint32_t accepted_token_num;
    uint32_t pos = accept_walk(draft_probs, draft_token_ids, target_probs, static_cast<IdType*>(nullptr), row_idx,
        num_speculative_tokens, d, &curand_state, &accepted_token_num);
    const uint32_t nchunks = ceil_div(d, BLOCK_THREADS * VEC_SIZE);
    const uint32_t i0 = blockIdx.y * chunks_per_cta;
    const uint32_t n_mine = i0 < nchunks ? min(chunks_per_cta, nchunks - i0) : 0;

    // pass A's chunks of this CTA: every load first, then the stock reductions in chunk order.
    vec_t<float, VEC_SIZE> relu_vec[kMaxChunksPerCta];
#pragma unroll
    for (uint32_t c = 0; c < kMaxChunksPerCta; ++c)
    {
        if (c < n_mine)
        {
            load_relu<VEC_SIZE, BLOCK_THREADS>(
                target_probs, draft_probs, row_idx, pos, num_speculative_tokens, d, i0 + c, tx, relu_vec[c]);
        }
    }
#pragma unroll
    for (uint32_t c = 0; c < kMaxChunksPerCta; ++c)
    {
        if (c < n_mine)
        {
            const uint32_t i = i0 + c;
            float relu_q_minus_p[VEC_SIZE];
#pragma unroll
            for (uint32_t j = 0; j < VEC_SIZE; ++j)
            {
                relu_q_minus_p[j] = relu_vec[c][j];
            }
            // pass A's statement (and pass B's aggregate_local): the same BlockReduce on the same values.
            float cs = BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
                           .Sum<VEC_SIZE>(relu_q_minus_p);
            if (tx == 0)
            {
                part_sum[row_idx * nchunks + i] = cs;
            }
            __syncthreads();
        }
    }

    // Publish; the last CTA of the request finishes it.
    if (tx == 0)
    {
        __threadfence();
        int const prev = atomicAdd(&counters[row_idx], 1);
        s_last = prev == static_cast<int>(gridDim.y) - 1;
    }
    __syncthreads();
    if (!s_last)
    {
        return;
    }
    __threadfence();

    // The stock walk's writes (every thread writes the same ids, as the stock kernel's threads do).
    {
        curandStatePhilox4_32_10_t walk_state;
        curand_init(philox_seed, row_idx, philox_offset, &walk_state);
        uint32_t acc2;
        accept_walk(draft_probs, draft_token_ids, target_probs, output_token_ids, row_idx, num_speculative_tokens, d,
            &walk_state, &acc2);
    }
    if (tx == 0)
    {
        output_accepted_token_num[row_idx] += accepted_token_num;
        output_emitted_draft_token_num[row_idx] += pos;
        counters[row_idx] = 0;
    }
    for (uint32_t i = tx; i < nchunks; i += BLOCK_THREADS)
    {
        s_sums[i] = __ldcg(part_sum + row_idx * nchunks + i);
    }
    __syncthreads();
    if (tx == 0)
    {
        float sum_relu_q_minus_p = 0;
        for (uint32_t i = 0; i < nchunks; ++i)
        {
            sum_relu_q_minus_p += s_sums[i];
        }
        temp_storage.block_aggregate.value = sum_relu_q_minus_p;
    }
    temp_storage.sampled_id = d;
    __syncthreads();
    float sum_relu_q_minus_p = temp_storage.block_aggregate.value;
    float u = curand_uniform(&curand_state) * sum_relu_q_minus_p;

    if (tx == 0)
    {
        // pass B's walk over the partials: the chunk where its aggregate passes u, and the aggregate before it.
        float aggregate = 0;
        int stop = -1;
        for (uint32_t i = 0; i < nchunks; ++i)
        {
            float const c = s_sums[i];
            if (aggregate + c > u)
            {
                stop = static_cast<int>(i);
                break;
            }
            aggregate += c;
        }
        s_stop = stop;
        s_aggregate = aggregate;
        temp_storage.last_valid_id = -1;
    }
    __syncthreads();
    int const stop = s_stop;
    if (stop >= 0)
    {
        float aggregate_relu_q_minus_p = s_aggregate;
        vec_t<float, VEC_SIZE> relu_q_minus_p_vec;
        load_relu<VEC_SIZE, BLOCK_THREADS>(target_probs, draft_probs, row_idx, pos, num_speculative_tokens, d,
            static_cast<uint32_t>(stop), tx, relu_q_minus_p_vec);
        DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
            static_cast<uint32_t>(stop), d, [&](float x) { return x > 0; }, u, relu_q_minus_p_vec,
            aggregate_relu_q_minus_p, &temp_storage);
    }
    __syncthreads();
    int sampled_id = temp_storage.sampled_id;
    if (sampled_id == d)
    {
        // Rare: no index was picked. pass B's last_valid_id is the largest valid index of the last chunk it processed
        // (the stop chunk, else the last one) that has one: the stop chunk's was set above; the earlier ones are found
        // walking back (the stock value is order-free: a maximum). None anywhere: -1 (the stock kernel's is
        // uninitialized; rs_guard replaces any out-of-range id).
        int last_valid = temp_storage.last_valid_id;
        for (int i = stop >= 0 ? stop - 1 : static_cast<int>(nchunks) - 1; last_valid == -1 && i >= 0; --i)
        {
            vec_t<float, VEC_SIZE> relu;
            load_relu<VEC_SIZE, BLOCK_THREADS>(
                target_probs, draft_probs, row_idx, pos, num_speculative_tokens, d, static_cast<uint32_t>(i), tx, relu);
            int valid_index[VEC_SIZE];
#pragma unroll
            for (uint32_t j = 0; j < VEC_SIZE; ++j)
            {
                const uint32_t idx = (static_cast<uint32_t>(i) * BLOCK_THREADS + tx) * VEC_SIZE + j;
                valid_index[j] = (relu[j] > 0 && idx < d) ? static_cast<int>(idx) : -1;
            }
            __syncthreads();
            int mv = BlockReduce<int, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce_int)
                         .Reduce(valid_index, MaxReduceOp{});
            if (tx == 0)
            {
                s_stop = mv;
            }
            __syncthreads();
            last_valid = s_stop;
            __syncthreads();
        }
        sampled_id = last_valid;
    }
    output_token_ids[row_idx * (num_speculative_tokens + 1) + pos] = sampled_id;
    pos++;
    for (; pos < num_speculative_tokens + 1; ++pos)
    {
        output_token_ids[row_idx * (num_speculative_tokens + 1) + pos] = -1;
    }
}

//! Host launcher: the stock dispatch (block size, vector width, determinism, the temp storage as dynamic shared
//! memory) on the kernel above. ``part`` = batch * nchunks fp32 chunk sums;
//! ``counters`` [>= batch] int32, zero, left zero.
int64_t chain_split_slots(int64_t draft_slot_probs, int64_t slot_ids, int64_t slot_stride, int64_t draft_token_ids,
    int64_t target_probs, int64_t output_token_ids, int64_t output_accepted_token_num,
    int64_t output_emitted_draft_token_num, int64_t part, int64_t counters_i, int64_t batch_size_i,
    int64_t num_speculative_tokens_i, int64_t d_i, int64_t splits_i, bool deterministic, int64_t seed_arr_i,
    int64_t seed_val_i, int64_t offset_arr_i, int64_t offset_val_i, int64_t stream_i)
{
    using DType = float;
    using IdType = int;
    float* draft = reinterpret_cast<float*>(draft_slot_probs);
    int64_t const* slots = reinterpret_cast<int64_t const*>(slot_ids);
    uint64_t sstride = static_cast<uint64_t>(slot_stride);
    int* draft_ids = reinterpret_cast<int*>(draft_token_ids);
    float* target = reinterpret_cast<float*>(target_probs);
    int* out_ids = reinterpret_cast<int*>(output_token_ids);
    int* out_acc = reinterpret_cast<int*>(output_accepted_token_num);
    int* out_emit = reinterpret_cast<int*>(output_emitted_draft_token_num);
    int* counters = reinterpret_cast<int*>(counters_i);
    uint32_t batch_size = static_cast<uint32_t>(batch_size_i);
    uint32_t num_speculative_tokens = static_cast<uint32_t>(num_speculative_tokens_i);
    uint32_t d = static_cast<uint32_t>(d_i);
    uint64_t* seed_arr = reinterpret_cast<uint64_t*>(seed_arr_i);
    uint64_t seed_val = static_cast<uint64_t>(seed_val_i);
    uint64_t* offset_arr = reinterpret_cast<uint64_t*>(offset_arr_i);
    uint64_t offset_val = static_cast<uint64_t>(offset_val_i);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_i);

    const uint32_t vec_size = std::gcd(16 / sizeof(DType), d);
    auto compute_capacity = GetCudaComputeCapability();
    cudaError_t status = cudaSuccess;
    DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, {
        const uint32_t smem_size = sizeof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO>);
        DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {
            const uint32_t nchunks = ceil_div(d, BLOCK_THREADS * VEC_SIZE);
            if (nchunks > kMaxChunks)
            {
                return static_cast<int64_t>(cudaErrorInvalidValue);
            }
            uint32_t splits = std::max<uint32_t>(1, std::min<uint32_t>(static_cast<uint32_t>(splits_i), nchunks));
            uint32_t chunks_per_cta = ceil_div(nchunks, splits);
            if (chunks_per_cta > kMaxChunksPerCta)
            {
                chunks_per_cta = kMaxChunksPerCta;
            }
            const uint32_t grid_y = ceil_div(nchunks, chunks_per_cta);
            float* part_sum = reinterpret_cast<float*>(part);
            DISPATCH_DETERMINISTIC(deterministic, DETERMINISTIC, {
                auto kernel = rs_chain_split_kernel<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO, VEC_SIZE, DETERMINISTIC,
                    DType, IdType>;
                void* args[] = {&draft, &slots, &sstride, &draft_ids, &target, &part_sum, &counters, &out_ids, &out_acc,
                    &out_emit, &num_speculative_tokens, &d, &chunks_per_cta, &seed_arr, &seed_val, &offset_arr,
                    &offset_val};
                status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
                if (status == cudaSuccess)
                {
                    status = cudaLaunchKernel(
                        (void*) kernel, dim3(batch_size, grid_y), dim3(BLOCK_THREADS), args, smem_size, stream);
                }
            });
        });
    });
    return static_cast<int64_t>(status);
}

//! The number of vocabulary chunks (the partial buffer's second dimension) for a vocabulary of d entries.
int64_t chain_split_nchunks(int64_t d_i)
{
    const uint32_t d = static_cast<uint32_t>(d_i);
    const uint32_t vec_size = std::gcd(16 / sizeof(float), d);
    auto compute_capacity = GetCudaComputeCapability();
    int64_t n = 0;
    DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, { n = ceil_div(d, BLOCK_THREADS * vec_size); });
    return n;
}

} // namespace tllm_rs_chain_split

TVM_FFI_DLL_EXPORT_TYPED_FUNC(chain_split_slots, tllm_rs_chain_split::chain_split_slots);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(chain_split_nchunks, tllm_rs_chain_split::chain_split_nchunks);
