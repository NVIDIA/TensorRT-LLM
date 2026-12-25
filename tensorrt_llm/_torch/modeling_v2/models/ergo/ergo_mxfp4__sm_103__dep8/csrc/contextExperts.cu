// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ergo/csrc/expertKernel.cuh"
#include "ergo/ergo_mxfp4__sm_103__dep8/csrc/contextExperts.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
template <>
struct Schedule<8>
{
    static constexpr int kBlockM = 240;
    static constexpr int kStoreM = 40;
    static constexpr int kStages = 5;
    static constexpr int kSmemBytes = 224 * 1024;
    static constexpr bool kCooperative = false;
};

template struct ExpertGroup<ContextExperts::kRanks, ContextExperts::kMaxRows>;

template <>
struct Schedule<8, 1> : Schedule<8>
{
};

template struct ExpertGroup<PackedNormContextExperts::kRanks, PackedNormContextExperts::kMaxRows,
    PackedNormContextExperts::kVariant>;
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
