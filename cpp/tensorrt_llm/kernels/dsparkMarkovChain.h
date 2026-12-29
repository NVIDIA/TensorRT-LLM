/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace tensorrt_llm::kernels::dspark
{

// Batch-one dispatch limits tuned and validated on GB300 (SM103).
constexpr int kMarkovWidth = 256;
constexpr int kMinVocabulary = 4096;
constexpr int kMaxVocabulary = 131072;
constexpr int kMaxHops = 8;
constexpr int kColumnsPerBlock = 1024;
constexpr int kColumnsPerVector = 8;

//! Initialize private per-hop counters and load the anchor embedding.
void initializeMarkovChain(__nv_bfloat16 const* embeddings, int64_t const* bonus, int vocab, int hops,
    __nv_bfloat16* latent, int* arrivals, int32_t* nextTokens, cudaStream_t stream);

//! Reduce one BF16 base + BF16 bias row in FP32, then publish its token and optional next embedding.
void launchMarkovHop(__nv_bfloat16 const* base, __nv_bfloat16 const* bias, __nv_bfloat16 const* embeddings, int vocab,
    unsigned long long* candidates, int* arrivals, int32_t* token, int32_t* nextToken, __nv_bfloat16* nextLatent,
    cudaStream_t stream);

} // namespace tensorrt_llm::kernels::dspark
