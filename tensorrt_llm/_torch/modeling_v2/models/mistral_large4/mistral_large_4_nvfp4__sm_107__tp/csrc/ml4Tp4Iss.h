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

#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cuda_runtime_api.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::mistral_large4::tp4
{

constexpr int kRanks = 4;
constexpr int kBatch = 16;
constexpr int kRows = kBatch * 4;
constexpr int kMaxLength = 1'048'584;
constexpr int kBypass = 32'768;
constexpr int kAlignment = 128;
constexpr int kTopK = 2048;
constexpr int kBins = 2048;
constexpr int kGroupBins = 32;
constexpr int kMaxGroups = kBins / kGroupBins;
constexpr int kFineWords = kBins;
constexpr int kHistWords = kFineWords + kMaxGroups;
constexpr int kLevels = 3;
constexpr int kBoundaryCap = 4096;
constexpr int kNumBuffers = 3;
constexpr int kCompactClusterMinRows = 9;
constexpr int kMaxShard = 262'272;
constexpr int kMaxLocalBypass = 131'072;

// 3-slot Lamport symmetric workspace layout (uint32 words):
// Each slot holds [kLevels][kRows][kRanks][kHistWords], [kRows][kTopK], [kRows][2 * kBoundaryCap].
constexpr int64_t kHistRegionWords = int64_t{kRows} * kRanks * kHistWords;
constexpr int64_t kOutRegionWords = int64_t{kRows} * kTopK;
constexpr int64_t kBndRegionWords = int64_t{kRows} * kBoundaryCap * 2;
constexpr int64_t kBufferWords = int64_t{kLevels} * kHistRegionWords + kOutRegionWords + kBndRegionWords;
constexpr int64_t kWorkspaceWords = int64_t{kNumBuffers} * kBufferWords;

// Per-rank device state layout (int32 words, 8-byte aligned):
//   header[0]: error code (atomicExch on timeout / bad input)
//   row[r] at kStateHeaderWords + r * kRowStateWords:
//     [0..1]: uint64 arrival counter (epoch = arrivals >> 3; C=8 adds 1, C=4 adds 2 per CTA)
//     [2]: prev levelsUsed
//     [3]: prev outWords (totalSel)
//     [4]: prev bndPairs
constexpr int kStateHeaderWords = 4;
constexpr int kRowStateWords = 8;
constexpr int kStateWords = kStateHeaderWords + kRows * kRowStateWords;
constexpr int64_t kLocalBndWords = int64_t{kRows} * kBoundaryCap * 2;

struct ShardParams
{
    int const* lengths;
    int const* pages;
    int64_t stride;
    int width;
    int* contexts;
    int* table;
    int columns;
    int pageSize;
    int rank;
    int nextN;
    int bypass;
};

struct SelectParams
{
    float const* logits;
    int64_t stride;
    int columns;
    int const* lengths;
    int* output;
    uint32_t* multicast;
    uint32_t* local;
    int32_t* state;
    uint32_t* localBnd;
    int rows;
    int rank;
    int nextN;
    int bypass;
    uint64_t timeoutNs;
};

//! Maximum supported rows for cluster TP4 ISS on the current device, or zero if unsupported.
int residentRows();

//! Prepare one contiguous page range per sequence, including the scorer's verification lookahead.
void prepare(ShardParams const& p, int batch, cudaStream_t stream);

//! Emit the same causal top-2048 on each rank. All ranks must serialize calls on one workspace.
void select(SelectParams const& p, cudaStream_t stream);

} // namespace kernels::mistral_large4::tp4

TRTLLM_MV2_NAMESPACE_END
