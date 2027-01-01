/*
 * Copyright (c) 2020-2027, NVIDIA CORPORATION.  All rights reserved.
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

#pragma once

#include <cuda_runtime.h>

#include "fmhaKernels.h"
#include "fmhaRunnerParams.h"
#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/kernels/multiHeadAttentionCommon.h"

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{

class TllmGenFmhaRunner
{
public:
    // Constructor.
    explicit TllmGenFmhaRunner(Data_type dtypeQ, Data_type dtypeK, Data_type dtypeV, Data_type dtypeOut,
        int numEltsPerSageAttnBlkQ = 0, int numEltsPerSageAttnBlkK = 0, int numEltsPerSageAttnBlkP = 0,
        int numEltsPerSageAttnBlkV = 0, bool fusesDsv4InvRopeFp8Quant = false);

    TllmGenFmhaRunner() = default;

    // Check if fmha is supported.
    bool isSupported(TllmGenFmhaRunnerParams const& runnerParams) const;

    // Check if fmha is supported with additional info.
    std::pair<bool, std::string> isSupportedWithInfo(TllmGenFmhaRunnerParams const& runnerParams) const;

    // Whether run() would compile the kernel it selects for these params with NVRTC instead of launching a
    // precompiled one.
    bool usesNvrtc(TllmGenFmhaRunnerParams const& runnerParams);

    // Get the total device memory.
    size_t getTotalDeviceMemory() const;

    // Run the fmha kernel.
    void run(TllmGenFmhaRunnerParams const&);

    // A strided paged-context query needs a precompiled kernel with a Q tensor map.
    [[nodiscard]] bool tryRunWithQueryStride(TllmGenFmhaRunnerParams const&, int32_t strideElements);

private:
    // The input/output datatype.
    Data_type mDtypeQ, mDtypeK, mDtypeV, mDtypeOut;
    // The SM version.
    int mSM;
    // The total device memory.
    size_t mTotalDeviceMemory;
    // The class that stores all the kernels.
    TllmGenFmhaKernel* mKernel;
    // SageAttention extensions.
    int mNumEltsPerSageAttnBlkQ;
    int mNumEltsPerSageAttnBlkK;
    int mNumEltsPerSageAttnBlkP;
    int mNumEltsPerSageAttnBlkV;
    // Whether DSv4 inverse-RoPE + FP8 quant epilogue fusion is enabled.
    bool mFusesDsv4InvRopeFp8Quant;
};

} // namespace kernels

TRTLLM_NAMESPACE_END
