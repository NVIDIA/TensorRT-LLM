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

//! DecodeExperts plus this rank's half of the paired BF16 shared expert over both ranks' rows, in the same launch.
struct SharedDecodeExperts : ExpertGroup<16, 256, 3>
{
    static constexpr int kAlignment = DecodeExperts::kAlignment;
    static constexpr bool kAllowExtraSpace = DecodeExperts::kAllowExtraSpace;
    //! Both ranks' rows of the pair through this rank's 4096-wide half.
    static constexpr int kSharedRowsPerRow = 2;
    static constexpr int kSharedInter = kIntermediate;

    static bool accepts(int64_t rows) noexcept
    {
        return DecodeExperts::accepts(rows);
    }

    //! Run one layer's routed experts and this rank's shared expert half on the caller's stream.
    static cudaError_t launchShared(Peers const& addresses, int rank, void const* fc1, void const* fc1Scales,
        void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon, unsigned timeoutSeconds,
        void* output, SharedOperands const& shared, cudaStream_t stream);
};

//! SharedDecodeExperts that stores its half into both ranks' pair partials, so the feed-forward join needs no exchange.
struct PairedDecodeExperts : ExpertGroup<16, 256, 4>
{
    static constexpr int kAlignment = DecodeExperts::kAlignment;
    static constexpr bool kAllowExtraSpace = DecodeExperts::kAllowExtraSpace;
    static constexpr int kSharedRowsPerRow = SharedDecodeExperts::kSharedRowsPerRow;
    static constexpr int kSharedInter = SharedDecodeExperts::kSharedInter;

    static bool accepts(int64_t rows) noexcept
    {
        return DecodeExperts::accepts(rows);
    }

    //! `shared.out` is this rank's [2 x rows, kHidden] pair partials, at the same offset of every rank's workspace.
    static cudaError_t launchShared(Peers const& addresses, int rank, void const* fc1, void const* fc1Scales,
        void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon, unsigned timeoutSeconds,
        void* output, SharedOperands const& shared, cudaStream_t stream);
};
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
