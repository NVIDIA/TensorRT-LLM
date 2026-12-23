// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
constexpr int kRanks = 8;
constexpr int kMaxRows = 8192;
constexpr int kHidden = 8192;
constexpr int kIntermediate = 4096;
constexpr int kExpertsPerRank = 32;

struct ContextLayout
{
    int64_t bytes;
    int64_t activation;
    int64_t scales;
    int64_t expertIds;
    int64_t weights;
};

ContextLayout contextLayout();
bool supportsContextExperts(void* scratch);

cudaError_t invokeContextExperts(std::array<int64_t, kRanks> const& peers, int rank, void const* fc1,
    void const* fc1Scales, void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon,
    unsigned timeoutSeconds, void* output, cudaStream_t stream);
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
