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
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

//! The operand of the folded router's GEMM (DEP_ROUTER_FOLD): row r of out [numRows, width + hidden] is the exact
//! BF16 value of o_proj's MXFP8 activation row (E4M3 q [numRows, width] times 2^(scale - 127), scale the row's UE8M0
//! byte of its 32-element block in the 128x4-swizzled layout of mxfp8_quantize(x, True)), followed by the residual
//! row (bf16 [numRows, hidden]) as is. An E4M3 value times a power of two is exact in BF16 for every scale byte in
//! 1..254. width % 32 == 0, hidden % 8 == 0, all pointers 16-byte aligned. No PDL (a plain launch on its stream).
cudaError_t invokeRouterFoldOperand(uint8_t const* q, uint8_t const* sf, __nv_bfloat16 const* residual,
    __nv_bfloat16* out, int numRows, int width, int hidden, cudaStream_t stream);

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
