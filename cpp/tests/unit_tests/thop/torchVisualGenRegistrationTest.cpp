/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "torchFamilyRegistration.h"

namespace
{

constexpr TorchRegistration kRegistrations[] = {{"trtllm::block_causal_layout_", c10::DispatchKey::CUDA, true},
    {"trtllm::copy_kv_slots_", c10::DispatchKey::CUDA, true}, {"trtllm::dit_v_amax", c10::DispatchKey::CUDA, true},
    {"trtllm::fmha_dense_fp8", c10::DispatchKey::CUDA, true},
    {"trtllm::fmha_dense_fp8_is_supported", c10::DispatchKey::CompositeExplicitAutograd, true},
    {"trtllm::fused_adaptive_layernorm", c10::DispatchKey::CUDA, true},
    {"trtllm::fused_adaptive_layernorm_quant", c10::DispatchKey::CUDA, true},
    {"trtllm::fused_dit_gate_resid_norm_shift_scale", c10::DispatchKey::CUDA, true},
    {"trtllm::fused_dit_qk_norm_rope", c10::DispatchKey::CUDA, true},
    {"trtllm::fused_dit_qk_norm_rope_fp8", c10::DispatchKey::CUDA, true},
    {"trtllm::fused_dit_qk_norm_rope_fp8_supported", c10::DispatchKey::CompositeExplicitAutograd, true},
    {"trtllm::fused_dit_qk_norm_rope_quant_fp8", c10::DispatchKey::CUDA, true},
    {"trtllm::fused_dit_split_norm", c10::DispatchKey::CUDA, true},
    {"trtllm::fused_dit_split_norm_rope", c10::DispatchKey::CUDA, true},
    {"trtllm::fused_residual_norm_quant", c10::DispatchKey::CUDA, true},
    {"trtllm::fused_residual_norm_quant_supported", c10::DispatchKey::CompositeExplicitAutograd, true},
    {"trtllm::rotate_rows_", c10::DispatchKey::CUDA, true}, {"trtllm::sage_quantize", c10::DispatchKey::CUDA, true},
    {"trtllm::scatter_kv_slots_", c10::DispatchKey::CUDA, true}};

} // namespace

TEST(TorchVisualGenRegistration, SchemasAndDispatchKernels)
{
    expectTorchRegistrations(kRegistrations);
}

TEST(TorchVisualGenRegistration, ExcludesUnrelatedOperators)
{
    expectOnlyTorchFamily(kRegistrations);
}
