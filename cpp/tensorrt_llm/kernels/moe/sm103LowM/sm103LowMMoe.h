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

namespace kernels::sm103LowMMoe
{

constexpr int kTileN = 8;
constexpr int kTileM = 128;
constexpr int kMaxTile8Experts = 512;
constexpr int kMaxTile8Routes = 1024;
constexpr int kMaxRouteQuantExperts = 1024;
constexpr int kMaxRouteQuantTopK = 32;
constexpr int kFastSharedHidden = 5120;
constexpr int kFastSharedFc1MaxTokens = 8;
constexpr int kFastSharedFc2MaxTokens = 48;

//! Variants for the SM103 packed-sSFB 64-col TMEM FC2 kernel.
enum class LowMFc2Variant : int
{
    kCompact3Cta = 0,   //!< 3 stages, 3 CTAs/SM (60 KB SMEM), co-resides with FC1.
    kPipelined2Cta = 1, //!< 5 stages, 2 CTAs/SM (99 KB SMEM), deeper pipeline for multi-tile M.
};

//! Parameters for the 1-CTA tile-8 routing table builder.
struct BuildTile8TablesParams
{
    int32_t const* topkIds{nullptr}; //!< [numTokens, topK] global expert ids.
    int32_t numTokens{0};
    int32_t topK{0};
    int32_t localOffset{0};
    int32_t localNum{0};
    int32_t* e2p{nullptr};        //!< [numTokens * topK] expanded -> permuted index (-1 for remote).
    int32_t* p2t{nullptr};        //!< [maxCtas * 8] permuted -> token index.
    int32_t* ctaBatch{nullptr};   //!< [maxCtas] local expert id per tile-8 CTA.
    int32_t* ctaLimit{nullptr};   //!< [maxCtas] exclusive permuted row limit per tile-8 CTA.
    int32_t* numCtasPtr{nullptr}; //!< [1] active tile-8 CTA count.
    bool enablePdl{true};
};

//! Parameters for the SM103 tcgen05 NVFP4 MoE FC1+SwiGLU+Quant kernel.
struct LowMFc1Params
{
    uint8_t const* xq{nullptr};       //!< [numTokens, hiddenSize / 2] E2M1x2 activations.
    uint8_t const* xsf{nullptr};      //!< [numTokens, hiddenSize / 16] linear E4M3 activation scales.
    int32_t const* p2t{nullptr};      //!< [maxCtas * 8] permuted -> token index.
    int32_t const* ctaBatch{nullptr}; //!< [maxCtas] local expert id per tile-8 CTA.
    int32_t const* ctaLimit{nullptr}; //!< [maxCtas] exclusive permuted row limit per tile-8 CTA.
    int32_t const* numCtasPtr{nullptr};
    int32_t maxCtas{0};
    int32_t numLocalExperts{0};
    int32_t hiddenSize{0};          //!< Multiple of 512.
    int32_t intermediateSize{0};    //!< Multiple of 64.
    uint8_t const* w31{nullptr};    //!< [E_local, 2 * intermediateSize, hiddenSize / 2] shuffled E2M1x2.
    uint8_t const* w31Sf{nullptr};  //!< [E_local, 2 * intermediateSize, hiddenSize / 16] 128x4 E4M3 scales.
    float const* scaleC{nullptr};   //!< [E_local] output1_scale_scalar.
    float const* alpha1{nullptr};   //!< [E_local] output1_scale_gate_scalar.
    float const* clampLim{nullptr}; //!< Optional [E_local] gemm1_clamp_limit (nullptr = unclamped).
    uint8_t* hWs{nullptr};          //!< [maxCtas * 8, intermediateSize / 2] quantized FC1 output.
    uint8_t* hsf8x4Ws{nullptr};     //!< [maxCtas * (intermediateSize / 64) * 32] 8x4 E4M3 scales.
    bool compactM2{false};          //!< True when numTokens <= 2 (157 KB 4-stage, tcgen05.ld.x2).
    int32_t gridCtas{0};
    int32_t l2Promo{3};             //!< 0=none, 1=64B, 2=128B, 3=256B.
    bool enablePdl{true};
    int32_t pdlKt{-1};              //!< Mid-K PDL release tile index (-1 = kernel default).
};

//! Parameters for the SM103 64-col TMEM packed-sSFB NVFP4 MoE FC2 kernel.
struct LowMFc2Params
{
    uint8_t const* act{nullptr};        //!< [maxCtas * 8, intermediateSize / 2] E2M1x2 FC1 output.
    uint8_t const* actSf{nullptr};      //!< [maxCtas * (intermediateSize / 64) * 32] 8x4 E4M3 scales.
    uint8_t const* w2{nullptr};         //!< [E_local, hiddenSize, intermediateSize / 2] shuffled E2M1x2.
    uint8_t const* w2Sf{nullptr};       //!< [E_local, hiddenSize, intermediateSize / 16] 128x4 E4M3 scales.
    float const* scale{nullptr};        //!< [E_local] output2_scale_scalar.
    int32_t const* ctaBatch{nullptr};   //!< [maxCtas] local expert id per tile-8 CTA.
    int32_t const* ctaLimit{nullptr};   //!< [maxCtas] exclusive permuted row limit per tile-8 CTA.
    int32_t const* numCtasPtr{nullptr}; //!< [1] active tile-8 CTA count.
    int32_t maxCtas{0};
    int32_t numLocalExperts{0};
    int32_t hiddenSize{0};       //!< Multiple of 128.
    int32_t intermediateSize{0}; //!< Multiple of 256, or (multiple of 256) + 64 (e.g. 576).
    void* outBf16{nullptr};      //!< [maxCtas * 8, hiddenSize] BF16 output.
    LowMFc2Variant variant{LowMFc2Variant::kCompact3Cta};
    int32_t gridCtas{0};
    bool enablePdl{true};
    int32_t l2Promo{0};   //!< 0=none, 1=64B, 2=128B, 3=256B.
    bool zeroTail{false}; //!< Add +0.0f before scale for signed-zero cubin parity.
};

//! Parameters for the SM103 M-way parallel Split-K Route+Quant kernel.
struct LowMRouteQuantParams
{
    float const* parts{nullptr};          //!< [splits, numRows, numExperts] or [numRows, numExperts].
    int64_t splitStride{0};               //!< Stride between splits in elements.
    int64_t rowStride{0};                 //!< Stride between token rows in elements.
    int32_t splits{1};                    //!< One of {1, 2, 4, 8, 10}.
    int32_t numRows{0};                   //!< Active token count.
    int32_t bucketRows{0};                //!< Staged bucket row count (>= numRows).
    int32_t numExperts{0};                //!< Multiple of 32, in [32, 1024].
    int32_t topK{0};                      //!< In [1, 32].
    int32_t hiddenSize{0};                //!< Multiple of 64.
    float const* bias{nullptr};           //!< [numExperts] FP32 selection bias.
    void const* xBf16{nullptr};           //!< [numRows, hiddenSize] contiguous BF16 activations.
    float const* globalScale{nullptr};    //!< [1] FP32 global NVFP4 scale.
    int32_t* ids{nullptr};                //!< [numRows, topK] int32 selected expert ids.
    void* weights{nullptr};               //!< [bucketRows, topK] FP32 or BF16 routing weights.
    bool weightsBf16{false};
    uint32_t* xFp4{nullptr};              //!< [bucketRows, hiddenSize / 8] packed E2M1x8 output.
    uint8_t* xSf{nullptr};                //!< [bucketRows, hiddenSize / 16] linear E4M3 scales.
    void* stagedIds{nullptr};             //!< Optional [bucketRows, topK] int32 or int64 staged ids.
    bool stagedI32{false};
    int32_t const* slotOfExpert{nullptr}; //!< Optional expert->slot or replica slot table.
    bool replicas{false};
    int32_t* countHist{nullptr};          //!< Optional [numExperts] warmup placement histogram.
    int32_t const* countFlag{nullptr};    //!< Optional [1] counting enable flag.
    int32_t const* countBound{nullptr};   //!< Optional [1] live-row bound (-1 = none).
    int8_t const* countRows{nullptr};     //!< Optional [countRowsLen] row mask.
    int32_t countRowOffset{0};
    int64_t countRowsLen{0};
    int32_t const* liveRowWord{nullptr}; //!< Optional [1] int32 live-row word for dropping staged padding rows.
    float routedScalingFactor{1.0F};
    bool enablePdl{true};
    bool useHighM{false};       //!< Two independent CTAs per token, for H=5120, E=384, topK=6.
    uint8_t* xMx{nullptr};      //!< Optional [>=numRows, hiddenSize] E4M3 output.
    uint8_t* xMxScale{nullptr}; //!< Optional UE8M0 output in 128x4 scale atoms.
};

//! Parameters for the SM103 swap-AB FP8 shared-expert FC1+SwiGLU kernel.
struct FastSharedFc1Params
{
    int32_t numTokens{0};          //!< In [1, 8].
    int32_t halfN{0};              //!< Intermediate shard width, multiple of 8.
    void const* xBf16{nullptr};    //!< [numTokens, 5120] contiguous BF16 activations.
    uint8_t const* w13{nullptr};   //!< [2 * halfN, 5120] contiguous E4M3 gate|up weights.
    uint8_t const* s13{nullptr};   //!< [2 * halfN, 160] contiguous UE8M0 linear scales.
    float swigluLimit{0.0F};       //!< Positive BF16-representable clamp limit.
    void* outBf16{nullptr};        //!< [numTokens, halfN] contiguous BF16 output.
    bool enablePdl{true};
    bool releaseBeforeWait{false}; //!< Release FC2 weight loads before waiting for the input.
};

//! SM103 shared-expert down projection with contiguous, linearly scaled E4M3 weights.
struct FastSharedFc2Params
{
    int32_t numTokens{0};            //!< Number of input rows.
    int32_t k{0};                    //!< Padded width of the local shared expert.
    int32_t ctas{0};                 //!< Number of CTAs in the grid.
    void const* hidden{nullptr};     //!< [numTokens, k], BF16.
    uint8_t const* weights{nullptr}; //!< [5120, k], E4M3.
    uint8_t const* scales{nullptr};  //!< [5120, k / 32], UE8M0.
    void* out{nullptr};              //!< [numTokens, 5120], BF16.
    bool enablePdl{true};            //!< Wait for FC1 before reading hidden.
};

//! Returns true if the current device is SM103 and this binary includes the SM103 Low-M MoE kernels.
[[nodiscard]] bool isSupported();

//! Launches the 1-CTA tile-8 routing table builder.
void runBuildTile8Tables(BuildTile8TablesParams const& params, cudaStream_t stream);

//! Launches the SM103 Low-M tcgen05 NVFP4 FC1+SwiGLU+Quant kernel.
void runLowMFc1(LowMFc1Params const& params, cudaStream_t stream);

//! Launches the SM103 Low-M tcgen05 NVFP4 FC2 kernel.
void runLowMFc2(LowMFc2Params const& params, cudaStream_t stream);

//! Launches the SM103 M-way parallel Split-K Route+Quant kernel.
void runLowMRouteQuant(LowMRouteQuantParams const& params, cudaStream_t stream);

//! Launches the SM103 swap-AB FP8 shared-expert FC1+SwiGLU kernel.
void runFastSharedFc1(FastSharedFc1Params const& params, cudaStream_t stream);

//! Launches the SM103 swap-AB FP8 shared-expert FC2 kernel.
void runFastSharedFc2(FastSharedFc2Params const& params, cudaStream_t stream);

} // namespace kernels::sm103LowMMoe

TRTLLM_NAMESPACE_END
