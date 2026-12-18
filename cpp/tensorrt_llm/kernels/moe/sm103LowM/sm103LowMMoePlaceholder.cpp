/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/kernels/moe/sm103LowM/sm103LowMMoe.h"

TRTLLM_NAMESPACE_BEGIN

namespace kernels::sm103LowMMoe
{

bool isSupported()
{
    return false;
}

void runBuildTile8Tables(BuildTile8TablesParams const&, cudaStream_t)
{
    TLLM_THROW("sm103_build_tile8_tables requires a build with SM103 support");
}

void runLowMFc1(LowMFc1Params const&, cudaStream_t)
{
    TLLM_THROW("sm103_lowm_moe_fc1 requires a build with SM103 support");
}

void runLowMFc2(LowMFc2Params const&, cudaStream_t)
{
    TLLM_THROW("sm103_lowm_moe_fc2 requires a build with SM103 support");
}

void runLowMRouteQuant(LowMRouteQuantParams const&, cudaStream_t)
{
    TLLM_THROW("sm103_lowm_route_quant requires a build with SM103 support");
}

void runFastSharedFc1(FastSharedFc1Params const&, cudaStream_t)
{
    TLLM_THROW("sm103_fast_shared_fc1_swiglu requires a build with SM103 support");
}

void runFastSharedFc2(FastSharedFc2Params const&, cudaStream_t)
{
    TLLM_THROW("sm103_fast_shared_fc2_ab requires a build with SM103 support");
}

} // namespace kernels::sm103LowMMoe

TRTLLM_NAMESPACE_END
