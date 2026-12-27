// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ergo/csrc/expertLayout.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
struct DecodeExperts : ExpertGroup<16, 256>
{
    static constexpr int kAlignment = 256;
    static constexpr bool kAllowExtraSpace = true;

    //! Uniform verification of up to 16 requests, each one anchor and eight draft tokens.
    static bool accepts(int64_t rows) noexcept
    {
        return rows > 0 && rows % 9 == 0 && rows <= 16 * 9;
    }
};
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
