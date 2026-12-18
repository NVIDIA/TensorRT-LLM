/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Portions copyright (c) 2023-2025 by FlashInfer team.
 * SPDX-License-Identifier: Apache-2.0
 *
 * flashinfer 0.6.18's ChainSpeculativeSampling (include/flashinfer/sampling.cuh), with one change: the draft
 * probabilities of batch row b are read from row slot_ids[b] of the slot buffer [slots, max_draft_len, d] instead
 * of a gathered [batch, num_speculative_tokens, d] copy. Every load reads the same element the stock kernel reads
 * from the gathered copy, and every arithmetic statement, template argument (BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO,
 * VEC_SIZE, DETERMINISTIC) and the launch geometry are the stock kernel's; built through flashinfer's own JIT spec
 * (the sampling module's nvcc flags). Used by rs_slot_chain.py (TRTLLM_RS_SLOT_CHAIN=1).
 */
#include <flashinfer/sampling.cuh>

#include "tvm_ffi_utils.h"

namespace tllm_rs_slot_chain
{

using namespace flashinfer;
using namespace flashinfer::sampling;

template <uint32_t BLOCK_THREADS, BlockScanAlgorithm SCAN_ALGORITHM, BlockReduceAlgorithm REDUCE_ALGORITHM,
    uint32_t VEC_SIZE, bool DETERMINISTIC, typename DType, typename IdType>
__global__ FLASHINFER_SAMPLING_LAUNCH_BOUNDS(BLOCK_THREADS) void ChainSpeculativeSamplingSlots(DType* draft_slot_probs,
    int64_t const* slot_ids, uint64_t slot_stride, IdType* draft_token_ids, DType* target_probs,
    IdType* output_token_ids, IdType* output_accepted_token_num, IdType* output_emitted_draft_token_num,
    uint32_t num_speculative_tokens, uint32_t d, uint64_t* seed_arr, uint64_t seed_val, uint64_t* offset_arr,
    uint64_t offset_val)
{
    const uint32_t bx = blockIdx.x, tx = threadIdx.x;
    const uint32_t row_idx = bx;
    // The only change: this row's draft probabilities [num_speculative_tokens, d] start at its slot row.
    DType* draft_probs = draft_slot_probs + static_cast<uint64_t>(slot_ids[row_idx]) * slot_stride;

    uint64_t philox_seed = seed_arr ? seed_arr[0] : seed_val;
    uint64_t philox_offset = offset_arr ? offset_arr[0] : offset_val;

    curandStatePhilox4_32_10_t curand_state;
    curand_init(philox_seed, bx, philox_offset, &curand_state);

    extern __shared__ __align__(alignof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
        uint8_t smem_sampling[];
    auto& temp_storage
        = reinterpret_cast<SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>&>(smem_sampling);

    uint32_t pos = num_speculative_tokens;
    for (uint32_t i = 0; i < num_speculative_tokens; ++i)
    {
        IdType draft_id = draft_token_ids[row_idx * num_speculative_tokens + i];
        float q = target_probs[(row_idx * (num_speculative_tokens + 1) + i) * d + draft_id],
              p = draft_probs[i * d + draft_id];
        float u = curand_uniform(&curand_state);
        if (u * p < q)
        {
            output_token_ids[row_idx * (num_speculative_tokens + 1) + i] = draft_id;
        }
        else
        {
            pos = i;
            break;
        }
    }

    uint32_t emitted_token_num = pos;
    uint32_t accepted_token_num = pos;
    for (uint32_t i = pos; i < num_speculative_tokens; ++i)
    {
        int draft_id = draft_token_ids[row_idx * num_speculative_tokens + i];
        float q = target_probs[(row_idx * (num_speculative_tokens + 1) + i) * d + draft_id],
              p = draft_probs[i * d + draft_id];
        float u = curand_uniform(&curand_state);
        if (u * p < q)
        {
            ++accepted_token_num;
        }
    }

    if (tx == 0)
    {
        output_accepted_token_num[row_idx] += accepted_token_num;
        output_emitted_draft_token_num[row_idx] += emitted_token_num;
    }

    float sum_relu_q_minus_p = 0;
    vec_t<float, VEC_SIZE> q_vec, p_vec;
    float relu_q_minus_p[VEC_SIZE];
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i)
    {
        q_vec.fill(0);
        p_vec.fill(0);
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d)
        {
            q_vec.cast_load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * d
                + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
            if (pos != num_speculative_tokens)
            {
                p_vec.cast_load(draft_probs + pos * d + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
            }
        }
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j)
        {
            relu_q_minus_p[j] = max(q_vec[j] - p_vec[j], 0.0f);
        }
        sum_relu_q_minus_p += BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
                                  .Sum<VEC_SIZE>(relu_q_minus_p);
        __syncthreads();
    }
    if (tx == 0)
    {
        temp_storage.block_aggregate.value = sum_relu_q_minus_p;
    }
    temp_storage.sampled_id = d;
    __syncthreads();
    sum_relu_q_minus_p = temp_storage.block_aggregate.value;
    float u = curand_uniform(&curand_state) * sum_relu_q_minus_p;

    float aggregate_relu_q_minus_p(0);
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i)
    {
        q_vec.fill(0);
        p_vec.fill(0);
        if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d)
        {
            q_vec.cast_load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * d
                + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
            if (pos != num_speculative_tokens)
            {
                p_vec.cast_load(draft_probs + pos * d + i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
            }
        }

        vec_t<float, VEC_SIZE> relu_q_minus_p_vec;
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j)
        {
            relu_q_minus_p_vec[j] = max(q_vec[j] - p_vec[j], 0.0f);
        }

        DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(
            i, d, [&](float x) { return x > 0; }, u, relu_q_minus_p_vec, aggregate_relu_q_minus_p, &temp_storage);
        if (aggregate_relu_q_minus_p > u)
        {
            break;
        }
    }
    __syncthreads();
    int sampled_id = temp_storage.sampled_id;
    if (sampled_id == d)
    {
        sampled_id = temp_storage.last_valid_id;
    }
    output_token_ids[row_idx * (num_speculative_tokens + 1) + pos] = sampled_id;
    pos++;

    for (; pos < num_speculative_tokens + 1; ++pos)
    {
        output_token_ids[row_idx * (num_speculative_tokens + 1) + pos] = -1;
    }
}

// Host launcher: the stock ChainSpeculativeSampling's dispatch, verbatim, on the kernel above. Pointers come as
// int64 device addresses (the Python side checks dtypes, shapes, strides and devices before the call).
int64_t chain_speculative_sampling_slots(int64_t draft_slot_probs, int64_t slot_ids, int64_t slot_stride,
    int64_t draft_token_ids, int64_t target_probs, int64_t output_token_ids, int64_t output_accepted_token_num,
    int64_t output_emitted_draft_token_num, int64_t batch_size_i, int64_t num_speculative_tokens_i, int64_t d_i,
    bool deterministic, int64_t seed_arr_i, int64_t seed_val_i, int64_t offset_arr_i, int64_t offset_val_i,
    int64_t stream_i)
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
        dim3 nblks(batch_size);
        dim3 nthrs(BLOCK_THREADS);
        void* args[] = {&draft, &slots, &sstride, &draft_ids, &target, &out_ids, &out_acc, &out_emit,
            &num_speculative_tokens, &d, &seed_arr, &seed_val, &offset_arr, &offset_val};
        DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {DISPATCH_DETERMINISTIC(deterministic, DETERMINISTIC, {
            auto kernel = ChainSpeculativeSamplingSlots<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO, VEC_SIZE, DETERMINISTIC,
                DType, IdType>;
            status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
            if (status == cudaSuccess)
            {
                status = cudaLaunchKernel((void*) kernel, nblks, nthrs, args, smem_size, stream);
            }
        })});
    });
    return static_cast<int64_t>(status);
}

} // namespace tllm_rs_slot_chain

TVM_FFI_DLL_EXPORT_TYPED_FUNC(chain_speculative_sampling_slots, tllm_rs_slot_chain::chain_speculative_sampling_slots);
