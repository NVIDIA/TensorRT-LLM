// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ergo/csrc/expertKernel.cuh"
#include "ergo/ergo_mxfp4__sm_103__dep16/csrc/decodeExperts.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
template <>
struct Schedule<16>
{
    static constexpr int kBlockM = 128;
    static constexpr int kStoreM = 32;
    static constexpr int kStages = 7;
    static constexpr int kSmemBytes = 226 * 1024;
    static constexpr bool kCooperative = true;
};

template struct ExpertGroup<DecodeExperts::kRanks, DecodeExperts::kMaxRows>;
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
