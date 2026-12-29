// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ergo/csrc/expertBinding.h"
#include "ergo/ergo_mxfp4__sm_103__dep32/csrc/decodeExperts.h"

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("paired_decode_expert_layout() -> int[]");
    m.def(
        "paired_decode_experts(Tensor(a!)[] buffers, int rank, Tensor fc1_w, Tensor fc1_s, Tensor fc2_w, "
        "Tensor fc2_s, Tensor gamma, int rows, float eps, int timeout_seconds, Tensor x, Tensor shared_up, "
        "Tensor shared_down, Tensor(b!) partials) -> Tensor");
    m.def("paired_replica_decode_expert_layout() -> int[]");
    m.def(
        "paired_replica_decode_experts(Tensor(a!)[] buffers, int rank, Tensor fc1_w, Tensor fc1_s, Tensor fc2_w, "
        "Tensor fc2_s, Tensor gamma, int rows, float eps, int timeout_seconds, Tensor x, Tensor shared_up, "
        "Tensor shared_down, Tensor(b!) partials) -> Tensor");
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("paired_decode_expert_layout",
        &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::PairedDecodeExperts>::probe);
    m.impl("paired_replica_decode_expert_layout",
        &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::PairedReplicaDecodeExperts>::probe);
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl(
        "paired_decode_experts", &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::PairedDecodeExperts>::runPaired);
    m.impl("paired_replica_decode_experts",
        &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::PairedReplicaDecodeExperts>::runPaired);
}
