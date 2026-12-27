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

#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31Sm103Tp8
{

//! The widest score row the select ranks.
int selectTokenMajorMaxColumns();

//! Forced-tail top-16 per (head, row) of `scores` (FP32, `rowsTotal` = heads x rowsPerHead rows, head-major, row
//! stride `rowStride`, at most `maxColumns` columns), sorted ascending with -1 last, written token-major to
//! out[(row * heads + head) * 16]. rowN[r] is row r's valid page count (its own page last and forced). Launched as a
//! programmatic dependent of the score kernel. releaseDependents releases the dependent grid right after the
//! grid-dependency wait; the row lengths are then read after that wait too.
cudaError_t invokeSelectTokenMajor(float const* scores, int rowStride, int maxColumns, int const* rowN, int* out,
    int rowsTotal, int rowsPerHead, int heads, bool releaseDependents, cudaStream_t stream);

} // namespace minimaxM31Sm103Tp8
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
