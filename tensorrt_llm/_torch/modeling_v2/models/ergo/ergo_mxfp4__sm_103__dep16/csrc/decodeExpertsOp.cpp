// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ergo/csrc/expertBinding.h"
#include "ergo/ergo_mxfp4__sm_103__dep16/csrc/decodeExperts.h"

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def("decode_expert_layout() -> int[]");
    m.def(
        "decode_experts(Tensor(a!)[] buffers, int rank, Tensor fc1_w, Tensor fc1_s, Tensor fc2_w, "
        "Tensor fc2_s, Tensor gamma, int rows, float eps, int timeout_seconds) -> Tensor");
    m.def("shared_decode_expert_layout() -> int[]");
    m.def(
        "shared_decode_experts(Tensor(a!)[] buffers, int rank, Tensor fc1_w, Tensor fc1_s, Tensor fc2_w, "
        "Tensor fc2_s, Tensor gamma, int rows, float eps, int timeout_seconds, Tensor x, Tensor shared_up, "
        "Tensor shared_down) -> (Tensor, Tensor)");
    m.def("paired_decode_expert_layout() -> int[]");
    m.def(
        "paired_decode_experts(Tensor(a!)[] buffers, int rank, Tensor fc1_w, Tensor fc1_s, Tensor fc2_w, "
        "Tensor fc2_s, Tensor gamma, int rows, float eps, int timeout_seconds, Tensor x, Tensor shared_up, "
        "Tensor shared_down, Tensor(b!) partials) -> Tensor");
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("decode_expert_layout", &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::DecodeExperts>::probe);
    m.impl("shared_decode_expert_layout",
        &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::SharedDecodeExperts>::probe);
    m.impl("paired_decode_expert_layout",
        &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::PairedDecodeExperts>::probe);
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("decode_experts", &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::DecodeExperts>::run);
    m.impl(
        "shared_decode_experts", &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::SharedDecodeExperts>::runShared);
    m.impl(
        "paired_decode_experts", &TRTLLM_MV2_NS::ExpertBinding<TRTLLM_MV2_NS::kernels::PairedDecodeExperts>::runPaired);
}
