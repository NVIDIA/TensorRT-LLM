/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include "tensorrt_llm/common/tllmException.h"
#include "tensorrt_llm/kernels/fusedQKNormRopeKernel.h"

#include <gtest/gtest.h>

namespace
{

class FusedQKNormRopeDtypeTest : public ::testing::TestWithParam<cudaDataType_t>
{
};

TEST_P(FusedQKNormRopeDtypeTest, RejectsUnsupportedDtypeBeforeLaunching)
{
    EXPECT_THROW(tensorrt_llm::kernels::launchFusedQKNormRope(nullptr, 1, 2, 1, 1, 64, 64, 1e-5F, nullptr, nullptr,
                     GetParam(), 10000.0F, false, nullptr, 1.0F, 0.0F, 0.0F, 1.0F, nullptr, true, false, false, 0, 0),
        tensorrt_llm::common::TllmException);
}

INSTANTIATE_TEST_SUITE_P(
    UnsupportedDtypes, FusedQKNormRopeDtypeTest, ::testing::Values(CUDA_R_32F, CUDA_R_64F, CUDA_R_32I, CUDA_R_8F_E4M3));

} // namespace
