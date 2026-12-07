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

#include <cstdint>
#include <cuda_runtime_api.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2Sm103
{

constexpr int kH8Heads = 8, kHeadDim = 512, kSwaRowBytes = 528, kMainRowBytes = 288, kH8KeyRowBytes = 1040;
constexpr uint32_t kH8FlagMapped = 1U << 0, kH8FlagSwaI64 = 1U << 1, kH8FlagMainI64 = 1U << 2, kH8FlagQRope = 1U << 3,
                   kH8FlagORope = 1U << 4, kH8FlagSwaVec16 = 1U << 5, kH8FlagMainVec8 = 1U << 6,
                   kH8FlagUsePdl = 1U << 7, kH8FlagInputsReady = 1U << 8, kH8FlagMainReady = 1U << 9,
                   kH8FlagPlainEdge = 1U << 10;

struct H8SparseDecodeParams
{
    uint16_t const* q{nullptr};
    uint8_t const *swaPool{nullptr}, *mainPool{nullptr}, *rowsIn{nullptr};
    void const *swaIndices{nullptr}, *mainIndices{nullptr};
    int32_t const *table{nullptr}, *qPositions{nullptr};
    int64_t const *requests{nullptr}, *visible{nullptr};
    float const *sink{nullptr}, *qCosSin{nullptr};
    uint16_t* out{nullptr};
    uint8_t *outFp8{nullptr}, *outSf{nullptr}, *rowsOut{nullptr};
    int64_t* slotsOut{nullptr};
    int64_t swaStride{0}, mainStride{0}, swaIdxStride{0}, mainIdxStride{0}, tableStride{0};
    int64_t pageSize{1}, maxPositions{0}, swaCap{0}, mainCap{0};
    int32_t rows{0}, sfRows{0}, swaWidth{0}, mainWidth{0}, tableRows{0}, tableCols{0};
    float scaleLog2{0.0F};
    uint32_t flags{0};
    bool outMxfp8{false};
};

bool isSupported();
void runH8SparseDecode(H8SparseDecodeParams const& params, cudaStream_t stream);
void runLowMMxfp8(bool isNorm1280, void const* x, void const* weight, int32_t const* positions, float const* cosSin,
    void* yOpt, uint8_t* qOut, uint8_t* sOut, int32_t numRows, int64_t strideXm, float eps, bool enablePdl,
    cudaStream_t stream);

} // namespace kernels::csa2Sm103

TRTLLM_NAMESPACE_END
