// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ergo/csrc/expertBinding.h"
#include "ergo/ergo_mxfp4__sm_103__dep8/csrc/contextExperts.h"

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("context_expert_layout() -> int[]");
    m.def(
        "context_experts(Tensor(a!)[] buffers, int rank, Tensor fc1_w, Tensor fc1_s, Tensor fc2_w, "
        "Tensor fc2_s, Tensor gamma, int rows, float eps, int timeout_seconds) -> Tensor");
    m.def("packed_norm_context_expert_layout() -> int[]");
    m.def(
        "packed_norm_context_experts(Tensor(a!)[] buffers, int rank, Tensor fc1_w, Tensor fc1_s, Tensor fc2_w, "
        "Tensor fc2_s, Tensor gamma, int rows, float eps, int timeout_seconds) -> Tensor");
    m.def("shared_context_expert_layout() -> int[]");
    m.def(
        "shared_context_experts(Tensor(a!)[] buffers, int rank, Tensor fc1_w, Tensor fc1_s, Tensor fc2_w, "
        "Tensor fc2_s, Tensor gamma, int rows, float eps, int timeout_seconds, Tensor x, Tensor shared_up, "
        "Tensor shared_down) -> (Tensor, Tensor)");
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("context_expert_layout", &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::ContextExperts>::probe);
    m.impl("packed_norm_context_expert_layout",
        &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::PackedNormContextExperts>::probe);
    m.impl("shared_context_expert_layout",
        &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::SharedContextExperts>::probe);
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("context_experts", &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::ContextExperts>::run);
    m.impl("packed_norm_context_experts",
        &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::PackedNormContextExperts>::run);
    m.impl("shared_context_experts",
        &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::SharedContextExperts>::runShared);
}
