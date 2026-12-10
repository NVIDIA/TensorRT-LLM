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

constexpr int kHeadDim = 512, kSwaRowBytes = 528, kMainRowBytes = 288, kPrefixDescWidth = 5;

struct PrefixGatherParams
{
    uint32_t const* pages;
    int32_t const *table, *descriptors;
    void const* visible;
    uint32_t* keysOut;
    int32_t *scalesOut, *rowsOut;
    uint8_t* validOut;
    int32_t pieces, tableRows, columns, pageSize, rows;
    int64_t tableStride, maxPositions, capacity, totalKeys, visibleLen;
    bool visibleInt32;
};

struct SharedCompactWorklistParams
{
    uint8_t const* mainPool;
    void const* mainLogical;
    int64_t const *swaSlots, *mainSlots, *p64[6];
    int32_t const *positions, *table;
    int64_t* swaStarts;
    int32_t *selected, *indices, *lengths, *wl[3];
    int64_t d[8], swaRs, swaCs, mainRs, mainCs, slotRs, slotCs, mainCapacity, mainStride, tableStride;
    int32_t wlCap, count, swaWidth, mainWidth, tableRows, tableCols;
    bool reuseMain, premapped, logicalInt64;
};

struct SharedDecodeWorklistParams
{
    uint8_t const *swaPool, *mainPool;
    int32_t const *swaPages, *mainPages, *selected, *wlRows, *wlSlots;
    int64_t const* p64[3];
    float const* sc[3];
    int32_t *wlMeta, *mainScales;
    uint8_t* bank;
    float *bmm1Scale, *bmm2Scale;
    uint32_t* counter;
    int64_t d[6], swaCapacity, swaStride, mainCapacity, mainStride, swaPageStride, mainPageStride;
    int32_t rows, swaPageCols, mainPageCols, wlCap;
    float softmaxScale;
};

bool isSupported();
void runPrefixGather(PrefixGatherParams const& params, cudaStream_t stream);
void runSharedCompactWorklist(SharedCompactWorklistParams const& params, cudaStream_t stream);
void runSharedDecodeWorklist(SharedDecodeWorklistParams const& params, cudaStream_t stream);
void runGatherRmsNormBf16D512(void const* src, void const* indices, bool indicesInt64, void const* weight, void* out,
    int64_t outRows, int64_t srcRows, int64_t srcRowStride, float eps, cudaStream_t stream);

} // namespace kernels::csa2Sm103

TRTLLM_NAMESPACE_END
