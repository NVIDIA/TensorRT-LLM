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

#include "tensorrt_llm/common/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::lm_head_argmax
{

constexpr int kSm103HeadHidden = 5120;
constexpr int kSm103HeadMaxRows = 16;

//! Check the current device and prime the kernel attributes before graph capture.
bool prepareBf16HeadSm103();

//! Fold the BF16-rounded projection of [rows, 5120] and [weightRows, 5120] into pre-zeroed
//! [rows] unsigned keys. Use the CuTe argmax epilogue format. All NaNs rank first.
cudaError_t launchBf16HeadSm103(__nv_bfloat16 const* x, __nv_bfloat16 const* weight, unsigned long long* keys, int rows,
    int weightRows, int validVocab, int vocabOffset, int smCount, bool pdl, cudaStream_t stream);

} // namespace kernels::lm_head_argmax

TRTLLM_NAMESPACE_END
