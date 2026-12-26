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

// MV2-EXCEPTION(kernel): the sm_103 TP4 ModelCore's csrc/attnSelectTokenMajor.cu, except that a select releasing its
// dependent reads the row lengths after its grid-dependency wait; a ModelCore cannot import a sibling.
// The generation rows' top-16 block select in one kernel: MSA's forced-tail selection (m3::warp_rank_row /
// m3::block_rank_row, the same selected set, ties included), the 16 ids sorted ascending with -1 last in registers,
// written token-major [rows, heads, 16] into the table the sparse decode attention reads. Launched as a programmatic
// dependent of the score kernel: the scores are read after the grid-dependency wait. A row's length (written by the
// step's plan refresh, before the score) is read before that wait, or, when the select releases its dependent (the
// score kernel then releases the select once its page loads are issued), right after it.

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/csrc/attnMsaTopk/m3_topk.cuh"
#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__tp8/csrc/attnSelectTokenMajor.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31Sm103Tp8
{
namespace
{

namespace topk = ::minimaxM31Tp8MsaTopk;

// Lanes 0..15 hold one row's 16 ids (-1 padded). Write them ascending, -1 last. All 32 lanes call.
__device__ __forceinline__ void storeSorted16(int v, int lane, int* __restrict__ dst)
{
    unsigned const key = (lane < topk::kTopK) ? (v < 0 ? 0xFFFFFFFFu : static_cast<unsigned>(v)) : 0xFFFFFFFFu;
    int rank = 0;
#pragma unroll
    for (int j = 0; j < topk::kTopK; ++j)
    {
        unsigned const kj = __shfl_sync(0xFFFFFFFFu, key, j);
        rank += (kj < key) || (kj == key && j < lane);
    }
    if (lane < topk::kTopK)
    {
        dst[rank] = v;
    }
}

// The row's valid page count around the grid-dependency wait. Without kRelease it is read before the wait. With
// kRelease it is read after the wait, and the dependent grid (which reads the table after its own wait, which waits
// for this grid to complete) is released right after that read.
template <bool kRelease>
__device__ __forceinline__ int rowLengthAroundWait(int const* __restrict__ rowN, int row)
{
    int n = kRelease ? 0 : __ldg(rowN + row);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (kRelease)
    {
        n = __ldcg(rowN + row);
        asm volatile("griddepcontrol.launch_dependents;");
    }
    return n;
}

// Rows of at most 257 columns: one warp per row, kRowsPerBlock rows per CTA. Row r of the head-major score / length
// arrays is (head r / R, row r % R); its sorted ids go to out[(r % R) * heads + r / R].
template <bool kRelease>
__global__ __launch_bounds__(topk::kThreads) void selectWarpKernel(float const* __restrict__ scores,
    int const* __restrict__ rowN, int* __restrict__ out, int rowStride, int rowsTotal, int rowsPerHead, int heads)
{
    __shared__ int sel[topk::kRowsPerBlock][topk::kTopK];
    int const tid = static_cast<int>(threadIdx.x);
    int const lane = tid & 31;
    int const warp = tid >> 5;
    int const row = static_cast<int>(blockIdx.x) * topk::kRowsPerBlock + warp;
    if (warp >= topk::kRowsPerBlock || row >= rowsTotal)
    {
        return;
    }
    int* dst = out + (static_cast<size_t>(row % rowsPerHead) * heads + row / rowsPerHead) * topk::kTopK;
    int const n = rowLengthAroundWait<kRelease>(rowN, row);
    if (n <= topk::kTopK)
    {
        // A short row: ids 0..n-1, then -1 (already ascending).
        if (lane < topk::kTopK)
        {
            dst[lane] = (lane < n) ? lane : -1;
        }
        return;
    }
    int const nvm = n - 1;
    float const* p = scores + static_cast<size_t>(row) * static_cast<size_t>(rowStride);
    float pre[topk::kWarpKeys];
#pragma unroll
    for (int i = 0; i < topk::kWarpKeys; ++i)
    {
        int const idx = i * 32 + lane;
        pre[i] = (idx < nvm) ? __ldcg(p + idx) : 0.0f;
    }
    topk::warp_rank_row(nvm, pre, sel[warp]);
    __syncwarp();
    storeSorted16(lane < topk::kTopK ? sel[warp][lane] : 0, lane, dst);
}

// Rows of more than 257 columns: one row per 256-thread CTA.
template <bool kRelease>
__global__ __launch_bounds__(topk::kThreads) void selectBlockKernel(float const* __restrict__ scores,
    int const* __restrict__ rowN, int* __restrict__ out, int rowStride, int rowsTotal, int rowsPerHead, int heads)
{
    __shared__ topk::SelectSmem s;
    __shared__ int sel[topk::kTopK];
    int const tid = static_cast<int>(threadIdx.x);
    int const lane = tid & 31;
    int const row = static_cast<int>(blockIdx.x);
    if (row >= rowsTotal)
    {
        return;
    }
    int* dst = out + (static_cast<size_t>(row % rowsPerHead) * heads + row / rowsPerHead) * topk::kTopK;
    int const n = rowLengthAroundWait<kRelease>(rowN, row);
    if (n <= topk::kTopK)
    {
        if (tid < topk::kTopK)
        {
            dst[tid] = (tid < n) ? tid : -1;
        }
        return;
    }
    int const nvm = n - 1;
    float const* p = scores + static_cast<size_t>(row) * static_cast<size_t>(rowStride);
    float pre[topk::kPrefetchKeys];
#pragma unroll
    for (int i = 0; i < topk::kPrefetchKeys; ++i)
    {
        int const id = tid + i * topk::kThreads;
        pre[i] = (id < nvm) ? __ldcg(p + id) : 0.0f;
    }
    topk::block_rank_row<0>(nvm, p, pre, s, sel);
    if (tid < 32)
    {
        __syncwarp();
        storeSorted16(lane < topk::kTopK ? sel[lane] : 0, lane, dst);
    }
}

} // namespace

int selectTokenMajorMaxColumns()
{
    return topk::kMaximumColumns;
}

cudaError_t invokeSelectTokenMajor(float const* scores, int rowStride, int maxColumns, int const* rowN, int* out,
    int rowsTotal, int rowsPerHead, int heads, bool releaseDependents, cudaStream_t stream)
{
    if (rowsTotal == 0)
    {
        return cudaSuccess;
    }
    bool const warpFamily = maxColumns - 1 <= topk::kThreads;
    int const rowsPerBlock = warpFamily ? topk::kRowsPerBlock : 1;
    int const blocks = rowsTotal / rowsPerBlock + (rowsTotal % rowsPerBlock != 0);
    int const threads = warpFamily ? rowsPerBlock * 32 : topk::kThreads;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(blocks);
    config.blockDim = dim3(threads);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    auto const warpKernel = releaseDependents ? selectWarpKernel<true> : selectWarpKernel<false>;
    auto const blockKernel = releaseDependents ? selectBlockKernel<true> : selectBlockKernel<false>;
    if (warpFamily)
    {
        return cudaLaunchKernelEx(&config, warpKernel, scores, rowN, out, rowStride, rowsTotal, rowsPerHead, heads);
    }
    return cudaLaunchKernelEx(&config, blockKernel, scores, rowN, out, rowStride, rowsTotal, rowsPerHead, heads);
}

} // namespace minimaxM31Sm103Tp8
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
