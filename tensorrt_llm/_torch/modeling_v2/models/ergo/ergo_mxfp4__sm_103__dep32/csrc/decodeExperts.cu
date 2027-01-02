// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ergo/csrc/expertKernel.cuh"
#include "ergo/ergo_mxfp4__sm_103__dep32/csrc/decodeExperts.h"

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

template struct ExpertGroup<PairedDecodeExperts::kRanks, PairedDecodeExperts::kMaxRows, PairedDecodeExperts::kVariant>;

cudaError_t PairedDecodeExperts::launchShared(Peers const& addresses, int rank, void const* fc1, void const* fc1Scales,
    void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon, unsigned timeoutSeconds,
    void* output, SharedOperands const& shared, cudaStream_t stream)
{
    return Launch<kRanks, kMaxRows, kVariant>::run(
        addresses, rank, fc1, fc1Scales, fc2, fc2Scales, gamma, rows, epsilon, timeoutSeconds, output, stream, &shared);
}

template struct ExpertGroup<PairedReplicaDecodeExperts::kRanks, PairedReplicaDecodeExperts::kMaxRows,
    PairedReplicaDecodeExperts::kVariant, PairedReplicaDecodeExperts::kReplicas>;

cudaError_t PairedReplicaDecodeExperts::launchShared(Peers const& addresses, int rank, void const* fc1,
    void const* fc1Scales, void const* fc2, void const* fc2Scales, float const* gamma, int rows, float epsilon,
    unsigned timeoutSeconds, void* output, SharedOperands const& shared, cudaStream_t stream)
{
    return Launch<kRanks, kMaxRows, kVariant, kReplicas>::run(
        addresses, rank, fc1, fc1Scales, fc2, fc2Scales, gamma, rows, epsilon, timeoutSeconds, output, stream, &shared);
}
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
