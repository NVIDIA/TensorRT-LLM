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
constexpr int kHidden = 8192;
constexpr int kIntermediate = 4096;
constexpr int kExperts = 256;
constexpr int kTopK = 8;

//! Size and input offsets for one rank's expert workspace, in bytes.
struct ExpertLayout
{
    int64_t bytes;      //!< Total workspace size, including expert normalization data.
    int64_t activation; //!< MXFP8 token data offset.
    int64_t scales;     //!< Token scale offset.
    int64_t expertIds;  //!< Expert index offset.
    int64_t weights;    //!< Routing weight offset.
};

//! BF16 shared expert operands, (out, in) row-major projections. A context launch takes `x` and `out` as [rows,
//! kHidden] and [kHidden, kHidden] `up` and `down`; a decode launch takes both ranks' rows of a pair, [2 x rows,
//! kHidden], and this rank's halves, [kIntermediate, kHidden] up and [kHidden, kIntermediate] down. `inter` holds
//! relu(x)^2 rows. A decode launch with the pair return takes `out` in this rank's symmetric workspace; the partner's
//! rows of this rank's half go to the same offset of the partner's.
struct SharedOperands
{
    void const* x;
    void const* up;
    void const* down;
    void* inter;
    void* out;
};

//! The CUDA translation unit instantiates this interface for its own expert group and kernel variant. With
//! `Replicas` every rank holds that many more expert slots: copies of experts that other ranks own. Routes name
//! slots, `kRanks * kExpertsPerRank` of them.
template <int Ranks, int MaxRows, int Variant = 0, int Replicas = 0>
struct ExpertGroup
{
    static constexpr int kRanks = Ranks;
    static constexpr int kMaxRows = MaxRows;
    static constexpr int kVariant = Variant;
    static constexpr int kReplicas = Replicas;
    static constexpr int kExpertsPerRank = kExperts / kRanks + kReplicas;
    using Peers = std::array<int64_t, kRanks>;

    //! Return the rank-local workspace layout.
    static ExpertLayout layout();

    //! Check the tensor maps and concurrent cluster residency on this device.
    static bool supported(void* scratch);

    //! Run one layer on the caller's stream with peer buffers in rank order.
    static cudaError_t launch(Peers const& addresses, int rank, void const* fc1, void const* fc1Scales, void const* fc2,
        void const* fc2Scales, float const* gamma, int rows, float epsilon, unsigned timeoutSeconds, void* output,
        cudaStream_t stream);
};
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
