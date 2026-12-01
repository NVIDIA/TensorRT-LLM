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
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! Exact radix select of the CSA2 indexer tail (ported from cz-inference-engine 04989526,
//! recipes/deepseek_v41/kernels/index_select.cu). Per row of BF16 scores [m, c]:
//!   key(x) = x ^ (sign ? 0xFFFF : 0x8000), NaN -> 0xFFFF; columns >= lens[row] take -inf's key 0x007F.
//!   T = the k-th largest key. Selected = every key > T plus the lowest-index keys == T.
//! Output (TensorRT-LLM CSA2 contract, finalize_selection_): the selected columns in ascending column order,
//! mapped through positions[row] when given, with every selected -inf entry (only possible when T is -inf's key,
//! i.e. fewer than k finite scores) written as -1 at the tail. Rows whose positions ascend in column order (dense
//! columns, published CSA2 candidates) therefore come out as ascending positions followed by -1 padding.
struct Dsv41IndexSelectParams
{
    uint16_t const* score;      //!< BF16 bits [m, c], unit column stride
    int64_t scoreStride;        //!< row stride in elements
    int64_t const* lens;        //!< optional int64 [m] (stride lensStride): columns >= lens are masked; null = c
    int64_t lensStride;
    int32_t const* positions;   //!< optional int32 [posRows, c]: emitted value of column j of row r is
                                //!< positions[min(posRow0 + r, posRows - 1), j]; null = the column itself
    int64_t posStride;
    int32_t posRow0;
    int32_t posRows;
    int32_t* out;               //!< int32 [m, k], unit column stride
    int64_t outStride;
    int32_t m;
    int32_t c;
    int32_t k;
};

//! Dynamic shared memory budget of one CTA's key slice (bytes). A slice is ceil(c / cluster) columns rounded up to 8.
constexpr int32_t kDsv41IndexSelectSmemMax = 88 * 1024;

//! Whether (cluster, threads) is a built configuration: cluster 1, 2, 4 or 8; threads 512 or 1024.
bool isDsv41IndexSelectSupported(int32_t cluster, int32_t threads);

//! Launch the select on `stream`. Slices that fit kDsv41IndexSelectSmemMax run the shared-memory kernel (czie's
//! "v3": load fused with the first histogram pass, coarse 64-bin pick, one block scan in the emit); wider slices run
//! the global re-read kernel (czie's "v1"). `pdl` (512 threads, shared-memory kernel only) launches the PDL twin
//! with the programmatic-serialization attribute: it waits on griddepcontrol after zeroing its histograms and
//! triggers its dependents right away.
void invokeDsv41IndexSelect(
    Dsv41IndexSelectParams const& params, int32_t cluster, int32_t threads, bool pdl, cudaStream_t stream);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
