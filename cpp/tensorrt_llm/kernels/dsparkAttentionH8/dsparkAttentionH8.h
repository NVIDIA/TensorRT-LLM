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

#pragma once

#include "tensorrt_llm/common/config.h"

#include <cstdint>
#include <cuda_runtime_api.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::dsparkAttentionH8
{

inline constexpr int kHeads = 8;
inline constexpr int kHeadDim = 512;
inline constexpr int kDraftStorage = 8;
inline constexpr int kRopeDim = 64;

constexpr int clusterSizeForBatch(int64_t batch)
{
    return batch >= 8 ? 2 : (0 < batch && batch <= 4 ? 4 : 0);
}

//! BF16 queries [B, T, 8, 512], draft KV [B, 8, 512] and shared paged K/V [pages, pageSize, 512].
//! Context reads the absolute interval [max(0, position - min(length, 128)), min(position, capacity)).
struct Params
{
    uint16_t const* q;
    uint16_t const* draftKv;
    uint16_t const* kvPages;
    int32_t const* blockTables;
    int64_t const* positions;
    int64_t const* validLengths;
    int64_t const* capacities;
    float const* attnSink;
    float const* inverseRopeFreqs;
    uint16_t* out;
    int64_t pageStride;
    int64_t tableStride;
    int64_t pageCount;
    int64_t tableCols;
    int batch;
    int blockSize;
    int pageSize;
    float scaleLog2;
    bool usePdl;
    //! With usePdl: release dependents right after the dependency wait; every dependent must wait before reading out.
    bool releaseEarly;
};

//! Launches one cluster per query token on the supplied stream.
cudaError_t launch(Params const& params, cudaStream_t stream);

} // namespace kernels::dsparkAttentionH8

TRTLLM_NAMESPACE_END
