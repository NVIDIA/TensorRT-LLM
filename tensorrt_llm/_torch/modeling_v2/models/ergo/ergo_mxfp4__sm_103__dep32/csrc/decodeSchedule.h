// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ergo/csrc/expertKernel.cuh"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
//! DEP16's decode schedule: shared memory and stages do not depend on the rank count.
template <>
struct Schedule<32>
{
    static constexpr int kBlockM = 128;
    static constexpr int kStoreM = 32;
    static constexpr int kStages = 7;
    static constexpr int kSmemBytes = 226 * 1024;
    static constexpr bool kCooperative = true;
};

template <>
struct Schedule<32, 4> : Schedule<32>
{
};
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
