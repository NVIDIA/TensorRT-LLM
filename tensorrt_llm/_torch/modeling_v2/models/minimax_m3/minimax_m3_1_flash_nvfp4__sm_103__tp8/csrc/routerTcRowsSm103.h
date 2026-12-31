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

#pragma once

#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! The router's expert count, the most rows one launch takes and the multiple the hidden size must be of.
constexpr int kRouterTcRowsExperts = 128;
constexpr int kRouterTcRowsMaxRows = 48;
constexpr int kRouterTcRowsKMultiple = 1024;

//! The MiniMax-M3 TF32 tensor-core router with one cluster per (16-expert tile, 16-row tile): fp32 logits `out`
//! [m, 128] of bf16 `x` [m, k] (row stride `ldx`) times the fp32 weight `w` [128, k], and, when `qOut` is set,
//! the rows' NVFP4 quantization (`qOut` [m, k / 2], `sfOut` [m, k / 16] linear, global scale `*sfScale`). Each
//! output is computed by the same instructions as in the shared router kernel. The cluster size (16 CTAs when the
//! device co-schedules the 48-row grid's clusters, else 8) is picked once per process; cudaErrorNotSupported when
//! neither size can be configured.
cudaError_t launchRouterTcRows(__nv_bfloat16 const* x, int ldx, float const* w, float* out, int m, int k, uint8_t* qOut,
    uint8_t* sfOut, float const* sfScale, bool pdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
