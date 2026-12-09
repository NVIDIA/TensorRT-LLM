// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tensorrt_llm/visual_gen/common/namespace.h"
#include <cstdint>
#include <cuda_runtime_api.h>
TRTLLM_VG_NAMESPACE_BEGIN
cudaError_t quantAttributes(cudaFuncAttributes* attr, int64_t mode);
cudaError_t castAttributes(cudaFuncAttributes* attr, int64_t mode);
cudaError_t launchQuant(void const* input, float const* scale, float const* factor, void* output, int64_t count,
    int64_t mode, bool pdl, int64_t blocks, int64_t threads, cudaStream_t stream);
cudaError_t launchFactors(
    float const* scales, float* output, int64_t count, bool exactRn, bool pdl, cudaStream_t stream);
cudaError_t launchCast(void const* input, float* output, int64_t count, int64_t mode, int64_t blocks, int64_t threads,
    cudaStream_t stream);
TRTLLM_VG_NAMESPACE_END
