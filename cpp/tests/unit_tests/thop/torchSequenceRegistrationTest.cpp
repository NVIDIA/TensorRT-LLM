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

constexpr TorchRegistration kRegistrations[] = {{"trtllm::causal_conv1d_fwd", c10::DispatchKey::CUDA, true},
    {"trtllm::causal_conv1d_update", c10::DispatchKey::CUDA, true},
    {"trtllm::gdn_verify", c10::DispatchKey::CUDA, true},
    {"trtllm::mamba2_mtp_ssm_cache_update", c10::DispatchKey::CUDA, true},
    {"trtllm::mamba_conv1d", c10::DispatchKey::CUDA, true}, {"trtllm::selective_scan", c10::DispatchKey::CUDA, true}};

} // namespace

TEST(TorchSequenceRegistration, SchemasAndDispatchKernels)
{
    expectTorchRegistrations(kRegistrations);
}

TEST(TorchSequenceRegistration, ExcludesUnrelatedOperators)
{
    expectOnlyTorchFamily(kRegistrations);
}
