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
#include <cstdlib>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::mhc::sm103
{

//! Returns true only when compiled with sm_103a kernels and executing on an SM103 GPU.
bool isSupported();

// MPI workers can be reused by engines with different launch settings. Match
// the native SM103 default, but read the current environment for each launch.
inline bool isPdlEnabled()
{
    auto const* value = std::getenv("TRTLLM_ENABLE_PDL");
    return !(value && value[0] == '0' && value[1] == '\0');
}

//! Six-row TP8 projection and MNNVL mHC boundary. The TP workspace owns the three buffers.
void launchDkgObarSm103(uint8_t const* latent, uint8_t const* weight, uint8_t const* scales, uint8_t const* residual,
    float const* post, float const* comb, float const* pre, uint8_t const* norm, uint8_t* residualOut, uint8_t* out,
    uint8_t* quant, uint8_t* sf, float const* globalScale, float* local, float* multicast, uint32_t* flags, float eps,
    int rank, cudaStream_t stream);

void launchRouterSm103(__nv_bfloat16 const* x, __nv_bfloat16 const* weight, float* out, int rows, cudaStream_t stream);
void launchGateUpSm103(__nv_bfloat16 const* x, uint8_t const* weight, uint8_t const* scales, __nv_bfloat16* out,
    int rows, float limit, cudaStream_t stream);

//! Hardware-Cluster DSMEM MMA + Sinkhorn mHC coefficient kernel (M in [1, 128]).
//! Reads FP32 weight [24, 4*H] directly and splits each value into 3 exact BF16 parts in registers.
void launchMhcCoefSm103(__nv_bfloat16 const* residual, float const* weight, float const* scale, float const* base,
    float* preOut, float* postOut, float* combOut, int M, int hiddenSize, int sinkhornIters, float rmsEps, float hcEps,
    float sinkhornEps, float postMult, bool usePdl, bool releaseAfterWait, cudaStream_t stream);

enum class PostCollapseFoldMode : int32_t
{
    kNone = 0,
    kBf16 = 1,
    kBf16Two = 2,
    kSharedAdd = 3,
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
    float const* foldScores{nullptr};
    void const* foldIdx{nullptr};
    int64_t planeRowBytes{0};
    int64_t planeKBytes{0};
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
    int quantMode{0};   //!< 0: BF16 only, 1: BF16 + MXFP8, 2: MXFP8 only (skip BF16), 3: BF16 + linear NVFP4.
    bool resAfterWait{false};
    int clusterSize{0}; //!< 0 selects TMA for eligible M=32/128 folds or the default vector-load kernel.
    bool usePdl{true};
};

//! SM103 PostCollapseNorm with optional BF16 PostMoE fold and TMA residual staging.
void launchMhcPostCollapseNormSm103(MhcPostCollapseNormSm103Params const& params, cudaStream_t stream);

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
