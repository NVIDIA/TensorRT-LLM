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

#include <cstdint>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::mhc::sm103
{

//! Returns true only when compiled with sm_103a kernels and executing on an SM103 GPU.
bool isSupported();

//! Unified Hardware-Cluster DSMEM MMA + Sinkhorn mHC coefficient kernel (M in [1, 128]).
//! weightMode: 0 = FP32 [24, 4*H] (on-the-fly 3-part split), 1 = BF16 [24, 4*H],
//!             3 = exact pre-split BF16 [3, 24, 4*H] (full FP32 precision, coalesced 256-bit loads).
void launchMhcCoefSm103(__nv_bfloat16 const* residual, void const* weight, int weightMode, float const* scale,
    float const* base, float* preOut, float* postOut, float* combOut, int M, int hiddenSize, int sinkhornIters,
    float rmsEps, float hcEps, float sinkhornEps, float postMult, bool usePdl, bool releaseAfterWait,
    cudaStream_t stream);

enum class PostCollapseFoldMode : int32_t
{
    kNone = 0,
    kBf16 = 1,
    kBf16Two = 2,
    kSharedAdd = 3,
    kFp4 = 4,
    kFp4Two = 5,
};

struct MhcPostCollapseNormSm103Params
{
    __nv_bfloat16 const* x{nullptr};
    __nv_bfloat16 const* res{nullptr};
    float const* post{nullptr};
    float const* comb{nullptr};
    float const* pre{nullptr};
    __nv_bfloat16 const* weight{nullptr};
    __nv_bfloat16* resOut{nullptr};
    __nv_bfloat16* out{nullptr};
    uint8_t* qOut{nullptr};
    uint8_t* sfOut{nullptr};
    float const* nvfp4Scale{nullptr};
    float* sqOut{nullptr};
    void const* foldRows{nullptr};
    uint16_t const* foldSf{nullptr};
    float const* foldScores{nullptr};
    void const* foldIdx{nullptr};
    int64_t planeRowBytes{0};
    int64_t planeKBytes{0};
    int64_t sfRowElems{0};
    int64_t sfKElems{0};
    int64_t idxRowElems{0};
    int64_t pf0Addr{0};
    int64_t pf0Bytes{0};
    int64_t pf1Addr{0};
    int64_t pf1Bytes{0};
    int M{0};
    int hiddenSize{0};
    float normEps{0.0f};
    PostCollapseFoldMode foldMode{PostCollapseFoldMode::kNone};
    int foldTopk{0};
    int foldNumExperts{0};
    bool postUpdate{true};
    bool foldHasScores{false};
    bool foldIdxI32{true};
    int quantMode{0};   // 0: BF16 only, 1: BF16 + MXFP8, 2: MXFP8 only (skip BF16), 3: BF16 + linear NVFP4
    bool resAfterWait{false};
    int clusterSize{0}; // 0: auto (C=5/3/2 for Low-M, C=1 for Mid/High-M)
    bool usePdl{true};
};

//! Unified SM103 256-bit & Hardware-Cluster (C=5/3/2) PostCollapseNorm + PostMoE Fold kernel.
void launchMhcPostCollapseNormSm103(MhcPostCollapseNormSm103Params const& params, cudaStream_t stream);

//! SM103 256-bit TopkReduce for 16e2m1xbf16 wire format (exact FP32 accumulation, optional extra_term).
void launchTopkReduceFp4V256(uint8_t const* combineQuant, uint16_t const* combineSf, void const* topkIndices,
    __nv_bfloat16 const* extraTerm, __nv_bfloat16* out, int64_t qRowBytes, int64_t qKBytes, int64_t sfRowElems,
    int64_t sfKElems, int64_t idxRowElems, int64_t exRowElems, int64_t outRowElems, int M, int hiddenSize, int topk,
    int numExperts, bool idxIsI32, bool usePdl, cudaStream_t stream);

//! SM103 80-thread/row champion m0 (RPB=2, 160T/CTA) fused Q-Norm (N=1280) + 128x4 swizzled NVFP4 quant.
//! Reads global scale from device pointer scaleFactorPtr (CUDA-Graph safe).
void launchQNormNvfp480tSm103(__nv_bfloat16 const* x, __nv_bfloat16 const* weight, __nv_bfloat16* normOut,
    uint8_t* quantOut, uint8_t* scaleOut, float const* scaleFactorPtr, int64_t M, int64_t xStride, float eps,
    bool usePdl, cudaStream_t stream);

//! SM103 256-bit BF16 -> 128x4 swizzled NVFP4 row quantization (N % 128 == 0, reads device scaleFactorPtr).
void launchNvfp4QuantizeV256Sm103(__nv_bfloat16 const* x, uint8_t* quantOut, uint8_t* scaleOut,
    float const* scaleFactorPtr, int64_t M, int64_t N, int64_t xStride, bool usePdl, cudaStream_t stream);

//! SM103 256-bit BF16 -> 128x4 swizzled MXFP8 row quantization (N % 128 == 0).
void launchMxfp8QuantizeV256Sm103(__nv_bfloat16 const* x, uint8_t* quantOut, uint8_t* scaleOut, int64_t M, int64_t N,
    int64_t xStride, bool usePdl, cudaStream_t stream);

//! SM103 100%-bitwise Q-Norm (N=1280) + 4-row scale-coalesced MXFP8 quantization.
void launchRmsNormMxfp81280Sm103(__nv_bfloat16 const* x, __nv_bfloat16 const* weight, __nv_bfloat16* normOut,
    uint8_t* quantOut, uint8_t* scaleOut, int32_t M, int64_t xStride, float eps, bool usePdl, cudaStream_t stream);

//! SM103 unified single-pass [M, 1792] -> Q-Norm (1280) + MXFP8 & SWA (512) K-Norm + RoPE + FP8 Scatter.
void launchFusedQNormMxfp8SwaScatterSm103(__nv_bfloat16 const* combined, __nv_bfloat16 const* qNormW, uint8_t* qFp8,
    uint8_t* qSf, __nv_bfloat16 const* kvNormW, int32_t const* positions, float const* cosSin, int64_t cosSinRows,
    uint8_t* swaPool, int64_t const* swaSlots, int32_t M, int64_t combinedStride, int64_t swaCapacity,
    int64_t swaPoolStride, int64_t swaSlotStride, float qEps, float kvEps, bool usePdl, cudaStream_t stream);

} // namespace kernels::mhc::sm103

TRTLLM_NAMESPACE_END
