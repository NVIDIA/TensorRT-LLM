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

//! Size and input offsets for one rank's expert workspace, in bytes.
struct ContextLayout
{
    int64_t bytes;      //!< Total workspace size, including expert normalization data.
    int64_t activation; //!< MXFP8 token data offset.
    int64_t scales;     //!< Token scale offset.
    int64_t expertIds;  //!< Expert index offset.
    int64_t weights;    //!< Routing weight offset.
};

//! Return the workspace layout for the DEP8 expert kernel.
ContextLayout contextLayout();

//! Check tensor maps and concurrent cluster residency on the current device.
bool supportsContextExperts(void* scratch);

//! Launch the routed experts with workspace addresses in rank order.
cudaError_t invokeContextExperts(std::array<int64_t, kRanks> const& addresses, int rank, void const* fc1,
    void const* fc1Scales, void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon,
    unsigned timeoutSeconds, void* output, cudaStream_t stream);
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
