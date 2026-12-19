/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "fusedDiTQKNormRopeKernel.h"
#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/mathUtils.h"
#include "tensorrt_llm/common/reduceKernelUtils.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <type_traits>

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{

////////////////////////////////////////////////////////////////////////////////////////////////////
//
// Per-head QK Norm + RoPE kernel (FLUX, Cosmos3, UniVideo)
//
// Each warp processes one head of one token (Q or K only; V is untouched).
// Supports:
//   - Precomputed cos/sin embeddings
//   - Dual-stream attention (text vs image norm weights)
//   - Interleaved or rotate_half RoPE modes
//
template <int head_dim, bool interleave>
__global__ void fusedDiTQKNormRopeKernel(__nv_bfloat16* qkv, // [num_tokens, total_heads * head_dim]
    int const num_heads_q, int const num_heads_k, int const num_heads_v, float const eps,
    __nv_bfloat16 const* q_weight,                           // [head_dim]
    __nv_bfloat16 const* k_weight,                           // [head_dim]
    __nv_bfloat16 const* q_add_weight,                       // [head_dim] or nullptr
    __nv_bfloat16 const* k_add_weight,                       // [head_dim] or nullptr
    float const* cos_emb,                                    // [cos_rows, head_dim]
    float const* sin_emb,                                    // [cos_rows, head_dim]
    int const num_tokens, int const num_txt_tokens,
    int const tokens_per_batch,                              // seq_len per batch element; 0 = flat (no batching)
    int const cos_seq_per_batch)                             // cos rows per batch for broadcast; 0 = no broadcast
{
    int const warpsPerBlock = blockDim.x / 32;
    int const warpId = threadIdx.x / 32;
    int const laneId = threadIdx.x % 32;

    int const globalWarpIdx = blockIdx.x * warpsPerBlock + warpId;

    int const total_qk_heads = num_heads_q + num_heads_k;

    // Map warp → (token, head type)
    int const tokenIdx = globalWarpIdx / total_qk_heads;
    int const localHeadIdx = globalWarpIdx % total_qk_heads;

    if (tokenIdx >= num_tokens)
    {
        return;
    }

    bool const isQ = localHeadIdx < num_heads_q;
    int const headIdx = isQ ? localHeadIdx : localHeadIdx - num_heads_q;

    int const num_heads = num_heads_q + num_heads_k + num_heads_v;

    // Each warp (32 threads) processes one head of head_dim elements.
    static_assert(
        head_dim % (32 * 2) == 0, "head_dim must be divisible by 64 (each warp thread gets even number of elements)");
    constexpr int numElemsPerThread = head_dim / 32;
    float elements[numElemsPerThread];
    constexpr int elemSizeBytes = numElemsPerThread * sizeof(__nv_bfloat16);
    static_assert(elemSizeBytes % 4 == 0, "elemSizeBytes must be a multiple of 4");
    constexpr int vecSize = elemSizeBytes / 4;
    using vec_T = typename tensorrt_llm::common::packed_as<uint, vecSize>::type;

    // Compute offset into packed QKV tensor (use int64_t to avoid overflow
    // when num_tokens * num_heads * head_dim > INT_MAX, e.g. WAN I2V 14B)
    int64_t offsetWarp;
    if (isQ)
    {
        offsetWarp = static_cast<int64_t>(tokenIdx) * num_heads * head_dim + headIdx * head_dim;
    }
    else
    {
        offsetWarp
            = static_cast<int64_t>(tokenIdx) * num_heads * head_dim + num_heads_q * head_dim + headIdx * head_dim;
    }
    int64_t offsetThread = offsetWarp + laneId * numElemsPerThread;

    // ---- Step 1: Load elements and compute sum of squares ----
    float sumOfSquares = 0.0f;
    {
        vec_T vec = *reinterpret_cast<vec_T const*>(&qkv[offsetThread]);
        for (int i = 0; i < vecSize; i++)
        {
            float2 vals = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<uint*>(&vec) + i));
            sumOfSquares += vals.x * vals.x;
            sumOfSquares += vals.y * vals.y;
            elements[2 * i] = vals.x;
            elements[2 * i + 1] = vals.y;
        }
    }

    // ---- Step 2: RMS normalization with dual-stream weight selection ----
    sumOfSquares = tensorrt_llm::common::warpReduceSum(sumOfSquares);
    float rms_rcp = rsqrtf(sumOfSquares / static_cast<float>(head_dim) + eps);

    // Select norm weight: text tokens use add_weight (if provided), image tokens use primary weight.
    // For batched input (B*S flattened), use modulo to get local token index within each batch element.
    int const localTokenIdx = (tokens_per_batch > 0) ? (tokenIdx % tokens_per_batch) : tokenIdx;
    bool const useAddWeight = (num_txt_tokens > 0) && (localTokenIdx < num_txt_tokens);

    __nv_bfloat16 const* weight_ptr;
    if (isQ)
    {
        weight_ptr = (useAddWeight && q_add_weight != nullptr) ? q_add_weight : q_weight;
    }
    else
    {
        weight_ptr = (useAddWeight && k_add_weight != nullptr) ? k_add_weight : k_weight;
    }

    for (int i = 0; i < numElemsPerThread; i++)
    {
        int dim = laneId * numElemsPerThread + i;
        float weight = __bfloat162float(weight_ptr[dim]);
        elements[i] *= rms_rcp * weight;
    }

    // ---- Step 3: Apply RoPE with precomputed cos/sin ----
    // Broadcast over B: when cos_seq_per_batch > 0, cos rows are < num_tokens and
    // each token mods its index into cos rows. Bit-identical to host-side .repeat().
    int const cos_tokenIdx = (cos_seq_per_batch > 0) ? (tokenIdx % cos_seq_per_batch) : tokenIdx;
    int64_t const embOffset = static_cast<int64_t>(cos_tokenIdx) * head_dim;

    if constexpr (interleave)
    {
        // Interleaved pairing: (element[2i], element[2i+1])
        for (int i = 0; i < numElemsPerThread; i += 2)
        {
            int dim = laneId * numElemsPerThread + i;
            float cos0 = cos_emb[embOffset + dim];
            float sin0 = sin_emb[embOffset + dim];
            float cos1 = cos_emb[embOffset + dim + 1];
            float sin1 = sin_emb[embOffset + dim + 1];

            float x = elements[i];
            float y = elements[i + 1];

            elements[i] = x * cos0 + (-y) * sin0;
            elements[i + 1] = y * cos1 + x * sin1;
        }
    }
    else
    {
        // rotate_half pairing: element[i] pairs with element[i + D/2].
        // Each of the 32 lanes owns numElemsPerThread = D/32 consecutive elements,
        // so the partner element at offset D/2 lives in the lane that is
        // (D/2) / (D/32) = 16 lanes away. XOR with 16 swaps the two halves.
        __syncwarp();
        constexpr int pairOffset = 16;

        float partner[numElemsPerThread];
        for (int i = 0; i < numElemsPerThread; i++)
        {
            partner[i] = __shfl_xor_sync(0xffffffff, elements[i], pairOffset);
            // First half (laneId < pairOffset): rotate_half = [-partner, self]
            // result[i] = elements[i] * cos - partner[i] * sin
            if (laneId < pairOffset)
            {
                partner[i] = -partner[i];
            }
        }
        __syncwarp();

        for (int i = 0; i < numElemsPerThread; i++)
        {
            int dim = laneId * numElemsPerThread + i;
            float cos_val = cos_emb[embOffset + dim];
            float sin_val = sin_emb[embOffset + dim];
            elements[i] = elements[i] * cos_val + partner[i] * sin_val;
        }
    }

    // ---- Step 4: Store back ----
    {
        vec_T vec;
        for (int i = 0; i < vecSize; i++)
        {
            __nv_bfloat162 vals = __float22bfloat162_rn(make_float2(elements[2 * i], elements[2 * i + 1]));
            reinterpret_cast<__nv_bfloat162&>(*(reinterpret_cast<uint*>(&vec) + i)) = vals;
        }
        vec_T* outputPtr = reinterpret_cast<vec_T*>(&qkv[offsetThread]);
        *outputPtr = vec;
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

//
// Per-head QK Norm + RoPE + static E4M3 quantization kernel (FLUX)
//
// Each warp processes one Q, K, or V head of one token.
//
template <int head_dim, bool interleave>
__global__ void fusedDiTQKNormRopeQuantFp8Kernel(__nv_bfloat16 const* qkv, __nv_fp8_e4m3* q_out, __nv_fp8_e4m3* k_out,
    __nv_fp8_e4m3* v_out, int const num_heads_q, int const num_heads_k, int const num_heads_v, float const eps,
    __nv_bfloat16 const* q_weight, __nv_bfloat16 const* k_weight, __nv_bfloat16 const* q_add_weight,
    __nv_bfloat16 const* k_add_weight, float const* q_dequant_scale, float const* k_dequant_scale,
    float const* v_dequant_scale, float const* cos_emb, float const* sin_emb, int const num_tokens,
    int const num_txt_tokens, int const tokens_per_batch, int const cos_seq_per_batch)
{
    int const warpsPerBlock = blockDim.x / 32;
    int const warpId = threadIdx.x / 32;
    int const laneId = threadIdx.x % 32;
    int const globalWarpIdx = blockIdx.x * warpsPerBlock + warpId;

    int const total_heads = num_heads_q + num_heads_k + num_heads_v;
    int const tokenIdx = globalWarpIdx / total_heads;
    int const localHeadIdx = globalWarpIdx % total_heads;
    if (tokenIdx >= num_tokens)
    {
        return;
    }

    bool const isQ = localHeadIdx < num_heads_q;
    bool const isK = !isQ && localHeadIdx < num_heads_q + num_heads_k;
    bool const isV = !isQ && !isK;
    int const headIdx
        = isQ ? localHeadIdx : (isK ? localHeadIdx - num_heads_q : localHeadIdx - num_heads_q - num_heads_k);

    static_assert(head_dim % (32 * 2) == 0, "head_dim must be divisible by 64 (each warp thread gets even elements)");
    constexpr int numElemsPerThread = head_dim / 32;
    constexpr int elemSizeBytes = numElemsPerThread * sizeof(__nv_bfloat16);
    static_assert(elemSizeBytes % 4 == 0, "elemSizeBytes must be a multiple of 4");
    constexpr int vecSize = elemSizeBytes / 4;
    using vec_T = typename tensorrt_llm::common::packed_as<uint, vecSize>::type;

    int64_t const inputHeadOffset
        = static_cast<int64_t>(tokenIdx) * total_heads * head_dim + static_cast<int64_t>(localHeadIdx) * head_dim;
    int64_t const inputThreadOffset = inputHeadOffset + laneId * numElemsPerThread;

    float elements[numElemsPerThread];
    float sumOfSquares = 0.0f;
    {
        vec_T vec = *reinterpret_cast<vec_T const*>(&qkv[inputThreadOffset]);
#pragma unroll
        for (int i = 0; i < vecSize; i++)
        {
            float2 vals = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<uint*>(&vec) + i));
            elements[2 * i] = vals.x;
            elements[2 * i + 1] = vals.y;
            if (!isV)
            {
                sumOfSquares += vals.x * vals.x;
                sumOfSquares += vals.y * vals.y;
            }
        }
    }

    if (!isV)
    {
        sumOfSquares = tensorrt_llm::common::warpReduceSum(sumOfSquares);
        float const rms_rcp = rsqrtf(sumOfSquares / static_cast<float>(head_dim) + eps);

        int const localTokenIdx = (tokens_per_batch > 0) ? (tokenIdx % tokens_per_batch) : tokenIdx;
        bool const useAddWeight = (num_txt_tokens > 0) && (localTokenIdx < num_txt_tokens);
        __nv_bfloat16 const* weight_ptr = isQ ? ((useAddWeight && q_add_weight != nullptr) ? q_add_weight : q_weight)
                                              : ((useAddWeight && k_add_weight != nullptr) ? k_add_weight : k_weight);

#pragma unroll
        for (int i = 0; i < numElemsPerThread; i++)
        {
            int const dim = laneId * numElemsPerThread + i;
            elements[i] *= rms_rcp * __bfloat162float(weight_ptr[dim]);
        }

        int const cos_tokenIdx = (cos_seq_per_batch > 0) ? (tokenIdx % cos_seq_per_batch) : tokenIdx;
        int64_t const embOffset = static_cast<int64_t>(cos_tokenIdx) * head_dim;
        if constexpr (interleave)
        {
#pragma unroll
            for (int i = 0; i < numElemsPerThread; i += 2)
            {
                int const dim = laneId * numElemsPerThread + i;
                float const x = elements[i];
                float const y = elements[i + 1];
                elements[i] = x * cos_emb[embOffset + dim] - y * sin_emb[embOffset + dim];
                elements[i + 1] = y * cos_emb[embOffset + dim + 1] + x * sin_emb[embOffset + dim + 1];
            }
        }
        else
        {
            __syncwarp();
            constexpr int pairOffset = 16;
            float partner[numElemsPerThread];
#pragma unroll
            for (int i = 0; i < numElemsPerThread; i++)
            {
                partner[i] = __shfl_xor_sync(0xffffffff, elements[i], pairOffset);
                if (laneId < pairOffset)
                {
                    partner[i] = -partner[i];
                }
            }
            __syncwarp();
#pragma unroll
            for (int i = 0; i < numElemsPerThread; i++)
            {
                int const dim = laneId * numElemsPerThread + i;
                elements[i] = elements[i] * cos_emb[embOffset + dim] + partner[i] * sin_emb[embOffset + dim];
            }
        }
    }

    __nv_fp8_e4m3* output = isQ ? q_out : (isK ? k_out : v_out);
    int const outputHeads = isQ ? num_heads_q : (isK ? num_heads_k : num_heads_v);
    int64_t const outputThreadOffset = static_cast<int64_t>(tokenIdx) * outputHeads * head_dim
        + static_cast<int64_t>(headIdx) * head_dim + laneId * numElemsPerThread;
    float const factor = 1.0f / (isQ ? q_dequant_scale[0] : (isK ? k_dequant_scale[0] : v_dequant_scale[0]));

    // The reference path stores Q/K to BF16 before the generic static quantizer.
    // Preserve that exact rounding boundary before applying the scale.
#pragma unroll
    for (int i = 0; i < numElemsPerThread; i += 2)
    {
        float2 vals = make_float2(elements[i], elements[i + 1]);
        if (!isV)
        {
            vals = __bfloat1622float2(__float22bfloat162_rn(vals));
        }
        vals.x *= factor;
        vals.y *= factor;
        reinterpret_cast<__nv_fp8x2_storage_t*>(&output[outputThreadOffset])[i / 2]
            = __nv_cvt_float2_to_fp8x2(vals, __NV_SATFINITE, __NV_E4M3);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void launchFusedDiTQKNormRope(void* qkv, int num_tokens, int num_heads_q, int num_heads_k, int num_heads_v,
    int head_dim, float eps, void const* q_weight, void const* k_weight, void const* q_add_weight,
    void const* k_add_weight, float const* cos_emb, float const* sin_emb, int num_txt_tokens, bool interleave,
    int tokens_per_batch, int cos_seq_per_batch, cudaStream_t stream)
{
    constexpr int blockSize = 256;

    int const warpsPerBlock = blockSize / 32;
    int const totalQKHeads = num_heads_q + num_heads_k;
    int const totalWarps = num_tokens * totalQKHeads;

    int const gridSize = common::divUp(totalWarps, warpsPerBlock);
    dim3 gridDim(gridSize);
    dim3 blockDim(blockSize);

#define LAUNCH_PER_HEAD_KERNEL(HEAD_DIM, INTERLEAVE)                                                                   \
    fusedDiTQKNormRopeKernel<HEAD_DIM, INTERLEAVE><<<gridDim, blockDim, 0, stream>>>(                                  \
        reinterpret_cast<__nv_bfloat16*>(qkv), num_heads_q, num_heads_k, num_heads_v, eps,                             \
        reinterpret_cast<__nv_bfloat16 const*>(q_weight), reinterpret_cast<__nv_bfloat16 const*>(k_weight),            \
        reinterpret_cast<__nv_bfloat16 const*>(q_add_weight), reinterpret_cast<__nv_bfloat16 const*>(k_add_weight),    \
        cos_emb, sin_emb, num_tokens, num_txt_tokens, tokens_per_batch, cos_seq_per_batch)

    if (interleave)
    {
        switch (head_dim)
        {
        case 64: LAUNCH_PER_HEAD_KERNEL(64, true); break;
        case 128: LAUNCH_PER_HEAD_KERNEL(128, true); break;
        case 256: LAUNCH_PER_HEAD_KERNEL(256, true); break;
        default: TLLM_THROW("Unsupported head dimension for fusedDiTQKNormRope: %d", head_dim);
        }
    }
    else
    {
        switch (head_dim)
        {
        case 64: LAUNCH_PER_HEAD_KERNEL(64, false); break;
        case 128: LAUNCH_PER_HEAD_KERNEL(128, false); break;
        case 256: LAUNCH_PER_HEAD_KERNEL(256, false); break;
        default: TLLM_THROW("Unsupported head dimension for fusedDiTQKNormRope: %d", head_dim);
        }
    }
#undef LAUNCH_PER_HEAD_KERNEL
}

void launchFusedDiTQKNormRopeQuantFp8(void const* qkv, void* q_out, void* k_out, void* v_out, int num_tokens,
    int num_heads_q, int num_heads_k, int num_heads_v, int head_dim, float eps, void const* q_weight,
    void const* k_weight, void const* q_add_weight, void const* k_add_weight, float const* q_dequant_scale,
    float const* k_dequant_scale, float const* v_dequant_scale, float const* cos_emb, float const* sin_emb,
    int num_txt_tokens, bool interleave, int tokens_per_batch, int cos_seq_per_batch, cudaStream_t stream)
{
    constexpr int blockSize = 256;
    int const warpsPerBlock = blockSize / 32;
    int const totalHeads = num_heads_q + num_heads_k + num_heads_v;
    int const totalWarps = num_tokens * totalHeads;
    dim3 gridDim(common::divUp(totalWarps, warpsPerBlock));
    dim3 blockDim(blockSize);

#define LAUNCH_QUANT_KERNEL(HEAD_DIM, INTERLEAVE)                                                                      \
    fusedDiTQKNormRopeQuantFp8Kernel<HEAD_DIM, INTERLEAVE><<<gridDim, blockDim, 0, stream>>>(                          \
        reinterpret_cast<__nv_bfloat16 const*>(qkv), reinterpret_cast<__nv_fp8_e4m3*>(q_out),                          \
        reinterpret_cast<__nv_fp8_e4m3*>(k_out), reinterpret_cast<__nv_fp8_e4m3*>(v_out), num_heads_q, num_heads_k,    \
        num_heads_v, eps, reinterpret_cast<__nv_bfloat16 const*>(q_weight),                                            \
        reinterpret_cast<__nv_bfloat16 const*>(k_weight), reinterpret_cast<__nv_bfloat16 const*>(q_add_weight),        \
        reinterpret_cast<__nv_bfloat16 const*>(k_add_weight), q_dequant_scale, k_dequant_scale, v_dequant_scale,       \
        cos_emb, sin_emb, num_tokens, num_txt_tokens, tokens_per_batch, cos_seq_per_batch)

    if (interleave)
    {
        switch (head_dim)
        {
        case 64: LAUNCH_QUANT_KERNEL(64, true); break;
        case 128: LAUNCH_QUANT_KERNEL(128, true); break;
        case 256: LAUNCH_QUANT_KERNEL(256, true); break;
        default: TLLM_THROW("Unsupported head dimension for fusedDiTQKNormRopeQuantFp8: %d", head_dim);
        }
    }
    else
    {
        switch (head_dim)
        {
        case 64: LAUNCH_QUANT_KERNEL(64, false); break;
        case 128: LAUNCH_QUANT_KERNEL(128, false); break;
        case 256: LAUNCH_QUANT_KERNEL(256, false); break;
        default: TLLM_THROW("Unsupported head dimension for fusedDiTQKNormRopeQuantFp8: %d", head_dim);
        }
    }
#undef LAUNCH_QUANT_KERNEL
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Fused full-dim RMSNorm + RoPE on packed QKV; Q and K share a single cos/sin pair.
// Strategy:
//   - 128 threads (4 warps) per token row; 2 rows per CTA, or 1 where 2 do not fit in shared memory.
//   - Phase 0a: cp.async Q + K + cos + sin (HBM -> SMEM) in one commit group.
//   - Phase 0b: sync load q_weight + k_weight -> regs (overlaps the cp.async transfers).
//   - Phase 1: sum^2_Q and sum^2_K together from SMEM, per-row reduce with packed (Q, K) warp slots.
//   - Phase 2: applies norm + RoPE to Q and K via shared cos/sin SMEM stage; writes HBM in place.
//
// When PER_HEAD_COS is false and CosT is float, each head consumes the same HEAD_DIM-wide cos/sin row. Stage that
// row once per token instead of replicating it for every head in SMEM. Keep the existing bf16 staging unchanged.
template <int HEAD_DIM, bool INTERLEAVE, bool PER_HEAD_COS, typename CosT, int ROWS_PER_BLOCK>
__global__ void fusedDiTQKNormFullDimRopeKernel(__nv_bfloat16* qkv, int const num_heads_q, int const num_heads_k,
    int const num_heads_v, float const eps, __nv_bfloat16 const* q_weight, __nv_bfloat16 const* k_weight,
    CosT const* cos_emb, CosT const* sin_emb, int const num_tokens, int const cos_seq_per_batch)
{
    constexpr int THREADS_PER_ROW = 128;
    constexpr int WARPS_PER_ROW = THREADS_PER_ROW / 32; // 4
    constexpr int CHUNK_ELEMS = 8;                      // uint4 = 8 bf16
    static_assert(HEAD_DIM % CHUNK_ELEMS == 0, "HEAD_DIM must be divisible by the vector width");
    // MAX_N = max(num_heads_q) * HEAD_DIM. 64 covers WAN-14B (40 heads) and
    // future ≤64-head models. One token row at 64h × 128 fits every SM90+ shared memory cap; the launcher stages
    // two rows per CTA only where both fit.
    constexpr int MAX_N = 64 * HEAD_DIM;
    constexpr int MAX_CHUNKS = (MAX_N + THREADS_PER_ROW * CHUNK_ELEMS - 1) / (THREADS_PER_ROW * CHUNK_ELEMS);

#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;");
#endif

    int const tid = threadIdx.x;
    int const row_in_block = tid / THREADS_PER_ROW;
    int const lane_in_row = tid % THREADS_PER_ROW;
    int const row_warp = lane_in_row >> 5;
    int const row_lane = lane_in_row & 31;

    int const tokenIdx = blockIdx.x * ROWS_PER_BLOCK + row_in_block;
    if (tokenIdx >= num_tokens)
        return;

    int const N = num_heads_q * HEAD_DIM; // num_heads_q == num_heads_k (enforced by launcher)
    int const chunks_per_row = (N + THREADS_PER_ROW * CHUNK_ELEMS - 1) / (THREADS_PER_ROW * CHUNK_ELEMS);
    int const num_heads_total = num_heads_q + num_heads_k + num_heads_v;
    int64_t const tokenBaseQ = static_cast<int64_t>(tokenIdx) * num_heads_total * HEAD_DIM;
    int64_t const tokenBaseK = tokenBaseQ + N;
    int const cos_tokenIdx = (cos_seq_per_batch > 0) ? (tokenIdx % cos_seq_per_batch) : tokenIdx;
    int64_t const embBase = PER_HEAD_COS ? static_cast<int64_t>(cos_tokenIdx) * num_heads_q * HEAD_DIM
                                         : static_cast<int64_t>(cos_tokenIdx) * HEAD_DIM;

    // SMEM layout: [Q row0][Q row1][K row0][K row1] bf16, [cos row0..1][sin row0..1] CosT, warp_sums.
    // Only the shared fp32 path is deduplicated. The bf16 and per-head paths keep their existing layout.
    constexpr bool kDeduplicateSharedCos = !PER_HEAD_COS && std::is_same_v<CosT, float>;
    int const cosStride = kDeduplicateSharedCos ? HEAD_DIM : N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* smem_q = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* smem_k = smem_q + ROWS_PER_BLOCK * N;
    CosT* smem_cos = reinterpret_cast<CosT*>(smem_raw + 2 * ROWS_PER_BLOCK * N * sizeof(__nv_bfloat16));
    CosT* smem_sin = smem_cos + ROWS_PER_BLOCK * cosStride;
    float* warp_sums = reinterpret_cast<float*>(
        smem_raw + 2 * ROWS_PER_BLOCK * N * sizeof(__nv_bfloat16) + 2 * ROWS_PER_BLOCK * cosStride * sizeof(CosT));

    // Phase 0a: cp.async Q + K + cos + sin -> SMEM (all in one commit group).
#pragma unroll
    for (int chunk = 0; chunk < MAX_CHUNKS; chunk++)
    {
        if (chunk >= chunks_per_row)
            continue;
        int const elemBase = chunk * THREADS_PER_ROW * CHUNK_ELEMS + lane_in_row * CHUNK_ELEMS;
        if (elemBase >= N)
            continue;
        __pipeline_memcpy_async(smem_q + row_in_block * N + elemBase, qkv + tokenBaseQ + elemBase, 16);
        __pipeline_memcpy_async(smem_k + row_in_block * N + elemBase, qkv + tokenBaseK + elemBase, 16);
        int const headIdx = elemBase / HEAD_DIM;
        int const baseDim = elemBase - headIdx * HEAD_DIM;
        int const cosHeadOff = PER_HEAD_COS ? headIdx * HEAD_DIM : 0;
        if constexpr (kDeduplicateSharedCos)
        {
            // Only the threads assigned to the first head stage the shared row.
            if (elemBase < HEAD_DIM)
            {
                __pipeline_memcpy_async(
                    smem_cos + row_in_block * HEAD_DIM + elemBase, cos_emb + embBase + elemBase, 16);
                __pipeline_memcpy_async(
                    smem_cos + row_in_block * HEAD_DIM + elemBase + 4, cos_emb + embBase + elemBase + 4, 16);
                __pipeline_memcpy_async(
                    smem_sin + row_in_block * HEAD_DIM + elemBase, sin_emb + embBase + elemBase, 16);
                __pipeline_memcpy_async(
                    smem_sin + row_in_block * HEAD_DIM + elemBase + 4, sin_emb + embBase + elemBase + 4, 16);
            }
        }
        else if constexpr (std::is_same_v<CosT, float>)
        {
            __pipeline_memcpy_async(
                smem_cos + row_in_block * N + elemBase, cos_emb + embBase + cosHeadOff + baseDim, 16);
            __pipeline_memcpy_async(
                smem_cos + row_in_block * N + elemBase + 4, cos_emb + embBase + cosHeadOff + baseDim + 4, 16);
            __pipeline_memcpy_async(
                smem_sin + row_in_block * N + elemBase, sin_emb + embBase + cosHeadOff + baseDim, 16);
            __pipeline_memcpy_async(
                smem_sin + row_in_block * N + elemBase + 4, sin_emb + embBase + cosHeadOff + baseDim + 4, 16);
        }
        else
        {
            __pipeline_memcpy_async(
                smem_cos + row_in_block * N + elemBase, cos_emb + embBase + cosHeadOff + baseDim, 16);
            __pipeline_memcpy_async(
                smem_sin + row_in_block * N + elemBase, sin_emb + embBase + cosHeadOff + baseDim, 16);
        }
    }
    __pipeline_commit();

    // Phase 0b: sync load q_weight + k_weight -> regs (overlaps cp.async transfers).
    uint4 q_w_cache[MAX_CHUNKS], k_w_cache[MAX_CHUNKS];
#pragma unroll
    for (int chunk = 0; chunk < MAX_CHUNKS; chunk++)
    {
        if (chunk >= chunks_per_row)
            continue;
        int const elemBase = chunk * THREADS_PER_ROW * CHUNK_ELEMS + lane_in_row * CHUNK_ELEMS;
        if (elemBase >= N)
            continue;
        int const headIdx = elemBase / HEAD_DIM;
        int const baseDim = elemBase - headIdx * HEAD_DIM;
        q_w_cache[chunk] = *reinterpret_cast<uint4 const*>(&q_weight[headIdx * HEAD_DIM + baseDim]);
        k_w_cache[chunk] = *reinterpret_cast<uint4 const*>(&k_weight[headIdx * HEAD_DIM + baseDim]);
    }

    // Phase 0c: wait + sync. The barrier makes the shared row visible to threads assigned to every head.
    __pipeline_wait_prior(0);
    __syncthreads();

    // Phase 1: compute sum²_Q and sum²_K together from SMEM.
    float q_sum2 = 0.0f, k_sum2 = 0.0f;
#pragma unroll
    for (int chunk = 0; chunk < MAX_CHUNKS; chunk++)
    {
        if (chunk >= chunks_per_row)
            continue;
        int const elemBase = chunk * THREADS_PER_ROW * CHUNK_ELEMS + lane_in_row * CHUNK_ELEMS;
        if (elemBase >= N)
            continue;
        uint4 const qv = *reinterpret_cast<uint4 const*>(&smem_q[row_in_block * N + elemBase]);
        uint4 const kv = *reinterpret_cast<uint4 const*>(&smem_k[row_in_block * N + elemBase]);
        uint const* qu = reinterpret_cast<uint const*>(&qv);
        uint const* ku = reinterpret_cast<uint const*>(&kv);
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            float2 qv2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&qu[i]));
            float2 kv2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&ku[i]));
            q_sum2 += qv2.x * qv2.x + qv2.y * qv2.y;
            k_sum2 += kv2.x * kv2.x + kv2.y * kv2.y;
        }
    }

    // Per-row reduce both at once: pack (q_sum, k_sum) per warp slot.
    q_sum2 = tensorrt_llm::common::warpReduceSum(q_sum2);
    k_sum2 = tensorrt_llm::common::warpReduceSum(k_sum2);
    // warp_sums layout: [row_in_block][2 * warp + (0=Q, 1=K)]
    if (row_lane == 0)
    {
        warp_sums[row_in_block * (2 * WARPS_PER_ROW) + 2 * row_warp + 0] = q_sum2;
        warp_sums[row_in_block * (2 * WARPS_PER_ROW) + 2 * row_warp + 1] = k_sum2;
    }
    __syncthreads();
    float q_total = 0.0f, k_total = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS_PER_ROW; w++)
    {
        q_total += warp_sums[row_in_block * (2 * WARPS_PER_ROW) + 2 * w + 0];
        k_total += warp_sums[row_in_block * (2 * WARPS_PER_ROW) + 2 * w + 1];
    }
    float const q_rms_rcp = rsqrtf(q_total / static_cast<float>(N) + eps);
    float const k_rms_rcp = rsqrtf(k_total / static_cast<float>(N) + eps);

    // Phase 2: apply norm + RoPE to Q and K, writing to HBM.
    // Cos/sin loaded from SMEM (same stage as Q+K), converted to fp32 at use.
    auto apply_chunk
        = [&](int chunk, __nv_bfloat16 const* smem_input, uint4 const* w_cache, int64_t tokenBaseOut, float rms_rcp)
    {
        int const elemBase = chunk * THREADS_PER_ROW * CHUNK_ELEMS + lane_in_row * CHUNK_ELEMS;
        if (elemBase >= N)
            return;
        uint4 const in_vec = *reinterpret_cast<uint4 const*>(&smem_input[row_in_block * N + elemBase]);
        uint4 const w_vec = w_cache[chunk];

        // CHUNK_ELEMS divides HEAD_DIM, so a vector never crosses a head boundary.
        int const cosIdx
            = kDeduplicateSharedCos ? (row_in_block * HEAD_DIM + elemBase % HEAD_DIM) : (row_in_block * N + elemBase);

        float cos_vals[CHUNK_ELEMS];
        float sin_vals[CHUNK_ELEMS];
        if constexpr (std::is_same_v<CosT, float>)
        {
            float4 const* cs = reinterpret_cast<float4 const*>(&smem_cos[cosIdx]);
            float4 const* ss = reinterpret_cast<float4 const*>(&smem_sin[cosIdx]);
            float4 c0 = cs[0], c1 = cs[1];
            float4 s0 = ss[0], s1 = ss[1];
            cos_vals[0] = c0.x;
            cos_vals[1] = c0.y;
            cos_vals[2] = c0.z;
            cos_vals[3] = c0.w;
            cos_vals[4] = c1.x;
            cos_vals[5] = c1.y;
            cos_vals[6] = c1.z;
            cos_vals[7] = c1.w;
            sin_vals[0] = s0.x;
            sin_vals[1] = s0.y;
            sin_vals[2] = s0.z;
            sin_vals[3] = s0.w;
            sin_vals[4] = s1.x;
            sin_vals[5] = s1.y;
            sin_vals[6] = s1.z;
            sin_vals[7] = s1.w;
        }
        else
        {
            uint4 const cp = *reinterpret_cast<uint4 const*>(&smem_cos[cosIdx]);
            uint4 const sp = *reinterpret_cast<uint4 const*>(&smem_sin[cosIdx]);
            uint const* cu = reinterpret_cast<uint const*>(&cp);
            uint const* su = reinterpret_cast<uint const*>(&sp);
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                float2 cv = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&cu[i]));
                float2 sv = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&su[i]));
                cos_vals[2 * i] = cv.x;
                cos_vals[2 * i + 1] = cv.y;
                sin_vals[2 * i] = sv.x;
                sin_vals[2 * i + 1] = sv.y;
            }
        }

        float elements[CHUNK_ELEMS];
        float w_vals[CHUNK_ELEMS];
        uint const* x_uints = reinterpret_cast<uint const*>(&in_vec);
        uint const* w_uints = reinterpret_cast<uint const*>(&w_vec);
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            float2 xv = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&x_uints[i]));
            float2 wv = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&w_uints[i]));
            elements[2 * i] = xv.x;
            elements[2 * i + 1] = xv.y;
            w_vals[2 * i] = wv.x;
            w_vals[2 * i + 1] = wv.y;
        }

#pragma unroll
        for (int i = 0; i < CHUNK_ELEMS; i++)
            elements[i] *= rms_rcp * w_vals[i];

        if constexpr (INTERLEAVE)
        {
#pragma unroll
            for (int i = 0; i < CHUNK_ELEMS; i += 2)
            {
                float const x = elements[i], y = elements[i + 1];
                elements[i] = x * cos_vals[i] + (-y) * sin_vals[i];
                elements[i + 1] = y * cos_vals[i + 1] + x * sin_vals[i + 1];
            }
        }
        else
        {
            constexpr int xor_mask = HEAD_DIM / 16;
            bool const negate = ((row_lane & xor_mask) == 0);
            unsigned const activeMask = __activemask();
#pragma unroll
            for (int i = 0; i < CHUNK_ELEMS; i++)
            {
                float p = __shfl_xor_sync(activeMask, elements[i], xor_mask);
                if (negate)
                {
                    p = -p;
                }
                elements[i] = elements[i] * cos_vals[i] + p * sin_vals[i];
            }
        }

        uint4 out_vec;
        uint* o_uints = reinterpret_cast<uint*>(&out_vec);
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            __nv_bfloat162 vals = __float22bfloat162_rn(make_float2(elements[2 * i], elements[2 * i + 1]));
            reinterpret_cast<__nv_bfloat162&>(o_uints[i]) = vals;
        }
        *reinterpret_cast<uint4*>(&qkv[tokenBaseOut + elemBase]) = out_vec;
    };

#pragma unroll
    for (int chunk = 0; chunk < MAX_CHUNKS; chunk++)
    {
        if (chunk >= chunks_per_row)
            continue;
        apply_chunk(chunk, smem_q, q_w_cache, tokenBaseQ, q_rms_rcp);
        apply_chunk(chunk, smem_k, k_w_cache, tokenBaseK, k_rms_rcp);
    }

#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Full-dim launch: norm range = num_heads_q * head_dim (LTX-2 mode).
// Requires num_heads_q == num_heads_k (block_size identical for grid.y=0/1).

void launchFusedDiTQKNormRopeFullDim(void* qkv, int num_tokens, int num_heads_q, int num_heads_k, int num_heads_v,
    int head_dim, float eps, void const* q_weight, void const* k_weight, void const* cos_emb, void const* sin_emb,
    bool interleave, bool per_head_cos, bool cos_is_bf16, int cos_seq_per_batch, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(num_heads_q == num_heads_k,
        "fusedDiTQKNormRopeFullDim: requires num_heads_q == num_heads_k (got %d, %d)", num_heads_q, num_heads_k);
    TLLM_CHECK_WITH_INFO(num_heads_q <= 64, "fusedDiTQKNormRopeFullDim: num_heads must be <= 64, got %d", num_heads_q);

    int const N = num_heads_q * head_dim;

    cudaLaunchAttribute attrs[1] = {};
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg = {};
    // SMEM = Q+K stage (bf16) + cos+sin stage (CosT) + warp_sums.
    size_t const cos_elem_size = cos_is_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    bool const deduplicateSharedCos = !per_head_cos && !cos_is_bf16;
    int const cosStride = deduplicateSharedCos ? head_dim : N;
    size_t const smemPerRow
        = 2 * N * sizeof(__nv_bfloat16) + 2 * cosStride * cos_elem_size + 2 * 4 /*WARPS_PER_ROW*/ * sizeof(float);
    // Two token rows per CTA, or one where the device's shared memory cannot hold two (e.g. SM120).
    int const rowsPerBlock
        = 2 * smemPerRow <= static_cast<size_t>(tensorrt_llm::common::getMaxSharedMemoryPerBlockOptin()) ? 2 : 1;
    cfg.gridDim = dim3((num_tokens + rowsPerBlock - 1) / rowsPerBlock);
    cfg.blockDim = dim3(128 * rowsPerBlock);
    cfg.dynamicSmemBytes = rowsPerBlock * smemPerRow;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    // Default per-CTA dynamic SMEM cap is 48 KB; raise it per kernel specialization.
#define LAUNCH_ROWS(HEAD_DIM, INTERLEAVE, PER_HEAD, COS_T, ROWS)                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        auto* kptr = fusedDiTQKNormFullDimRopeKernel<HEAD_DIM, INTERLEAVE, PER_HEAD, COS_T, ROWS>;                     \
        TLLM_CUDA_CHECK(cudaFuncSetAttribute(                                                                          \
            reinterpret_cast<void const*>(kptr), cudaFuncAttributeMaxDynamicSharedMemorySize, cfg.dynamicSmemBytes));  \
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kptr, reinterpret_cast<__nv_bfloat16*>(qkv), num_heads_q,             \
            num_heads_k, num_heads_v, eps, reinterpret_cast<__nv_bfloat16 const*>(q_weight),                           \
            reinterpret_cast<__nv_bfloat16 const*>(k_weight), reinterpret_cast<COS_T const*>(cos_emb),                 \
            reinterpret_cast<COS_T const*>(sin_emb), num_tokens, cos_seq_per_batch));                                  \
    } while (0)
#define LAUNCH(HEAD_DIM, INTERLEAVE, PER_HEAD, COS_T)                                                                  \
    do                                                                                                                 \
    {                                                                                                                  \
        if (rowsPerBlock == 2)                                                                                         \
            LAUNCH_ROWS(HEAD_DIM, INTERLEAVE, PER_HEAD, COS_T, 2);                                                     \
        else                                                                                                           \
            LAUNCH_ROWS(HEAD_DIM, INTERLEAVE, PER_HEAD, COS_T, 1);                                                     \
    } while (0)
#define DISPATCH(INTERLEAVE, PER_HEAD, COS_T)                                                                          \
    do                                                                                                                 \
    {                                                                                                                  \
        switch (head_dim)                                                                                              \
        {                                                                                                              \
        case 64: LAUNCH(64, INTERLEAVE, PER_HEAD, COS_T); break;                                                       \
        case 128: LAUNCH(128, INTERLEAVE, PER_HEAD, COS_T); break;                                                     \
        default: TLLM_THROW("Unsupported head_dim for fusedDiTQKNormRopeFullDim: %d", head_dim);                       \
        }                                                                                                              \
    } while (0)
#define DISPATCH_DTYPE(INTERLEAVE, PER_HEAD)                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        if (cos_is_bf16)                                                                                               \
            DISPATCH(INTERLEAVE, PER_HEAD, __nv_bfloat16);                                                             \
        else                                                                                                           \
            DISPATCH(INTERLEAVE, PER_HEAD, float);                                                                     \
    } while (0)
    if (interleave)
    {
        if (per_head_cos)
            DISPATCH_DTYPE(true, true);
        else
            DISPATCH_DTYPE(true, false);
    }
    else
    {
        if (per_head_cos)
            DISPATCH_DTYPE(false, true);
        else
            DISPATCH_DTYPE(false, false);
    }
#undef DISPATCH_DTYPE
#undef DISPATCH
#undef LAUNCH
#undef LAUNCH_ROWS
}

} // namespace kernels

TRTLLM_NAMESPACE_END
