// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ergo/csrc/expertLayout.h"

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
//! DEP16's paired decode experts over 32 ranks, eight local experts per rank: the routed experts of a uniform
//! verification step and this rank's half of the paired BF16 shared expert, whose partner's rows the launch returns.
struct PairedDecodeExperts : ExpertGroup<32, 256, 4>
{
    static constexpr int kAlignment = 256;
    static constexpr bool kAllowExtraSpace = true;
    //! Both ranks' rows of the pair through this rank's 4096-wide half.
    static constexpr int kSharedRowsPerRow = 2;
    static constexpr int kSharedInter = kIntermediate;

    //! Uniform verification of up to 16 requests per rank, each one anchor and eight draft tokens.
    static bool accepts(int64_t rows) noexcept
    {
        return rows > 0 && rows % 9 == 0 && rows <= 16 * 9;
    }

    //! `shared.out` is this rank's [2 x rows, kHidden] pair partials, at the same offset of every rank's workspace.
    static cudaError_t launchShared(Peers const& addresses, int rank, void const* fc1, void const* fc1Scales,
        void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon, unsigned timeoutSeconds,
        void* output, SharedOperands const& shared, cudaStream_t stream);
};

//! PairedDecodeExperts with one replica slot per rank: nine slots a rank, which the weights hold and routes name.
struct PairedReplicaDecodeExperts : ExpertGroup<32, 256, 4, 1>
{
    static constexpr int kAlignment = PairedDecodeExperts::kAlignment;
    static constexpr bool kAllowExtraSpace = PairedDecodeExperts::kAllowExtraSpace;
    static constexpr int kSharedRowsPerRow = PairedDecodeExperts::kSharedRowsPerRow;
    static constexpr int kSharedInter = PairedDecodeExperts::kSharedInter;

    static bool accepts(int64_t rows) noexcept
    {
        return PairedDecodeExperts::accepts(rows);
    }

    static cudaError_t launchShared(Peers const& addresses, int rank, void const* fc1, void const* fc1Scales,
        void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon, unsigned timeoutSeconds,
        void* output, SharedOperands const& shared, cudaStream_t stream);
};
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
