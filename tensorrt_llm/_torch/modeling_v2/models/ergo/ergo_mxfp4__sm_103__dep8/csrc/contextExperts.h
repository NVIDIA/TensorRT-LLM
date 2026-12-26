// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ergo/csrc/expertLayout.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
//! DeepGEMM's MegaMoE kernel. Only tests launch it, as the bitwise reference of PackedNormContextExperts.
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

//! The same exchange on the context kernel, which sends one squared norm per route row (contextMegaMoe.cuh).
struct PackedNormContextExperts : ExpertGroup<8, 8192, 1>
{
    static constexpr int kAlignment = ContextExperts::kAlignment;
    static constexpr bool kAllowExtraSpace = ContextExperts::kAllowExtraSpace;

    static bool accepts(int64_t rows) noexcept
    {
        return ContextExperts::accepts(rows);
    }
};

//! The packed-norm kernel that also runs the BF16 shared expert as tasks of the same launch. Its workspace layout
//! and routed rows equal PackedNormContextExperts'.
struct SharedContextExperts : ExpertGroup<8, 8192, 2>
{
    static constexpr int kAlignment = ContextExperts::kAlignment;
    static constexpr bool kAllowExtraSpace = ContextExperts::kAllowExtraSpace;
    //! This rank's rows through the whole 8192-wide shared expert.
    static constexpr int kSharedRowsPerRow = 1;
    static constexpr int kSharedInter = kHidden;

    static bool accepts(int64_t rows) noexcept
    {
        return ContextExperts::accepts(rows);
    }

    //! Run one layer's routed and shared experts on the caller's stream.
    static cudaError_t launchShared(Peers const& addresses, int rank, void const* fc1, void const* fc1Scales,
        void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon, unsigned timeoutSeconds,
        void* output, SharedOperands const& shared, cudaStream_t stream);
};
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
