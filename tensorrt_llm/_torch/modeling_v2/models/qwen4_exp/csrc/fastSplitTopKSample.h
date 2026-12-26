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

#pragma once

#include "tensorrt_llm/kernels/fusedSampling/fusedSamplingKernels.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::fast_split_topk_sample
{

constexpr int kFastSampleMaxRows = 32;
constexpr int kFastSampleMinVocab = 65536;
constexpr int kFastSampleMaxVocab = 262144;
constexpr int kFastSampleSplits = 32;
constexpr int kFastSampleMaxTopK = 32;
constexpr int kFastSampleTopPerSplit = 32;
constexpr int kFastSampleCandsPerRow = kFastSampleSplits * kFastSampleTopPerSplit; // 1024

constexpr int kShardedTpSize = 4;
constexpr int kShardedSplitsPerRank = kFastSampleSplits / kShardedTpSize;  // 8
constexpr int kShardedMaxRows = 16;
constexpr int kShardedMinShardCols = kFastSampleMinVocab / kShardedTpSize; // 16384
constexpr int kShardedMaxShardCols = kFastSampleMaxVocab / kShardedTpSize; // 65536
constexpr int kShardedSlots = 2;
constexpr int kShardedFastWordsPerSplit = 68; // ok, droppedMax, 32 * (logit, id), + 2 pad words

struct FastSplitTopKWorkspace
{
    float* candLogits{nullptr};      //!< [kFastSampleMaxRows, kFastSampleCandsPerRow]
    int32_t* candIds{nullptr};       //!< [kFastSampleMaxRows, kFastSampleCandsPerRow]
    float* splitDroppedMax{nullptr}; //!< [kFastSampleMaxRows, kFastSampleSplits]
    int32_t* splitOk{nullptr};       //!< [kFastSampleMaxRows, kFastSampleSplits]
};

struct ShardedFastSampleParams
{
    int32_t rank{0};
    int32_t shardCols{0};
    int32_t maxRows{0};
    size_t fastRegionWords{0};
    uint64_t* peerIpc[kShardedTpSize]{nullptr, nullptr, nullptr, nullptr};
    uint32_t* state{nullptr};     //!< [4]: {counter, finalizeTicket, 0, 0}
    float* fallbackRows{nullptr}; //!< [maxRows, kShardedTpSize * shardCols]
};

//! Bytes of the persistent per-device workspace used by launchFastSplitTopKSample.
size_t fastSplitTopKWorkspaceBytes();

//! Partition a 256-byte-aligned workspace buffer into typed views.
FastSplitTopKWorkspace sliceFastSplitTopKWorkspace(void* base);

//! Bytes of each rank's IpcMemory buffer for TP4 sharded fast sampling (fast slots + fallback shard slots).
size_t shardedFastSampleIpcBytes(int32_t maxRows, int32_t shardCols);

//! Offset (in uint64_t words) inside each rank's IpcMemory buffer where the fallback shard slots start.
size_t shardedFastSampleFastWords(int32_t maxRows);

//! Launch the 2-stage multi-CTA split-vocab Top-32 pre-reducer + exact warp finalize sampler.
template <typename T>
void launchFastSplitTopKSample(
    tensorrt_llm::kernels::FusedSamplingParams const& params, void* workspace, cudaStream_t stream);

//! Launch the TP4 sharded-vocab Top-32 pre-reducer (8 splits/rank over IPC) + exact finalize sampler.
void launchShardedFastSplitTopKSample(tensorrt_llm::kernels::FusedSamplingParams const& params,
    ShardedFastSampleParams const& sharded, cudaStream_t stream);

} // namespace kernels::fast_split_topk_sample

TRTLLM_MV2_NAMESPACE_END
