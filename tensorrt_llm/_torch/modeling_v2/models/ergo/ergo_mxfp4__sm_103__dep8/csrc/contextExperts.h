// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ergo/csrc/expertLayout.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
struct ContextExperts : ExpertGroup<8, 8192>
{
    static constexpr int kAlignment = 128;
    static constexpr bool kAllowExtraSpace = false;

    //! Every peer provides one physical row or more.
    static bool accepts(int64_t rows) noexcept
    {
        return rows > 0 && rows <= kMaxRows;
    }
};
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
