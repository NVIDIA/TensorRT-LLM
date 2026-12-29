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
#include <cuda_bf16.h>
#include <cuda_runtime.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::engram
{

constexpr int kEngramHiddenSize = 5120;
constexpr int kEngramHcMult = 4;
constexpr int kEngramFoldSlots = 6;
constexpr int kEngramFoldBlockSize = 16;
constexpr float kEngramE2m1Max = 6.F;
constexpr int kEngramSfBlockSize = 32;
constexpr int kEngramSfCols = kEngramHiddenSize / kEngramSfBlockSize;
constexpr int kEp2MaxCtas = 128;

//! Parameters for SM103 raw-int64 ADP Engram hash exchange.
struct AdpHashExchangeParams
{
    int64_t const* h0 = nullptr;
    int64_t const* h1 = nullptr;
    int64_t stride0 = 0;
    int64_t stride1 = 0;
    int64_t* gathered = nullptr;
    int32_t maxCount = 0;
    int32_t* counts = nullptr;
    int32_t* state = nullptr;
    int32_t* ticket = nullptr;
    uint64_t const* peers = nullptr;
    int64_t flagsByteBase = 0;
    int32_t count = 0;
    int32_t rank = 0;
    int32_t grid = 1;
    int32_t nranks = 0;
    int32_t numLayers = 0;
    int32_t capacity = 0;
    int32_t heads = 0;
    int32_t sleepNs = 128;
    bool cudaRlx = false;
};

//! Parameters for SM103 high-MLP 256-bit Grace C2C UVA Engram owner push.
struct AdpOwnerPushParams
{
    uint8_t const* weight = nullptr;
    uint8_t const* scale = nullptr;
    int64_t const* offsets = nullptr;
    int32_t const* counts = nullptr;
    int32_t const* state = nullptr;
    int32_t* ticket = nullptr;
    uint64_t const* peers = nullptr;
    int64_t rowsByteBase = 0;
    int64_t flagsByteBase = 0;
    int32_t maxCount = 0;
    int32_t numRows = 0;
    int32_t grid = 1;
    int32_t rank = 0;
    int32_t nranks = 0;
    int32_t layer = 0;
    int32_t numLayers = 0;
    int32_t capacity = 0;
    int32_t heads = 0;
    int32_t localHeads = 0;
    int32_t headStart = 0;
    int32_t dim = 256;
    int32_t rpt = 4;
    bool mxfp4 = false;
    bool cudaRlx = false;
};

//! Parameters for SM103 single-CTA ADP receive flag wait.
struct AdpReceiveWaitParams
{
    int32_t const* state = nullptr;
    uint64_t const* peers = nullptr;
    int64_t flagsByteBase = 0;
    int32_t rank = 0;
    int32_t nranks = 0;
    int32_t sleepNs = 64;
    bool cudaRlx = false;
};

//! Parameters for SM103 1-ahead L2-prefetch fused Engram gate + mHC collapse + RMSNorm (+ MXFP8).
struct FusedEngramGateCollapseNormParams
{
    // With packed rows, xPrev contains only the shared expert. Scales are BF16 block maxima.
    uint8_t const* packed = nullptr;
    __nv_bfloat16 const* scales = nullptr;
    int64_t const* experts = nullptr;
    int32_t numExperts = 0;
    __nv_bfloat16 const* xPrev = nullptr;
    __nv_bfloat16 const* hiddenIn = nullptr;
    float const* postMixPrev = nullptr;
    float const* combMixPrev = nullptr;
    __nv_bfloat16 const* kv = nullptr;
    float const* gateNormProd = nullptr;
    float const* preMix = nullptr;
    __nv_bfloat16 const* normWeight = nullptr;
    __nv_bfloat16* residualOut = nullptr;
    __nv_bfloat16* yBf16 = nullptr;
    uint8_t* yFp8 = nullptr;
    uint8_t* yTiledSf = nullptr;
    uint8_t const* tokenMask = nullptr;
    int32_t batchSize = 0;
    int32_t validRows = 0;
    float engramEps = 1.0e-5F;
    float normEps = 1.0e-6F;
};

//! Parameters for SM103 256-bit vectorized standalone Engram gate.
struct EngramGateParams
{
    __nv_bfloat16 const* hidden = nullptr;
    __nv_bfloat16 const* kv = nullptr;
    float const* weightProd = nullptr;
    __nv_bfloat16* output = nullptr;
    int32_t numTokens = 0;
    int32_t hcMult = 4;
    float eps = 1.0e-5F;
    bool addResidual = true;
    bool usePdl = false;
};

//! Parameters for SM103 zero-copy fused Engram packed lookup + direct EP=2 NVLink-5 peer write.
struct Ep2EngramLookupDirectP2pParams
{
    uint8_t const* weight = nullptr;
    uint8_t const* scale = nullptr;
    int64_t const* ids = nullptr;
    int64_t const* offsets = nullptr;
    uint8_t* localBase = nullptr;
    uint8_t* peerBase = nullptr;
    int64_t slotBytes = 0;
    uint32_t* state = nullptr;
    int32_t totalTokens = 0;
    int32_t r0Tokens = 0;
    int32_t myRank = 0;
    int32_t numHeads = 0;
    int32_t headStart = 0;
    int32_t localHeads = 0;
    int32_t packedRowBytes = 0;
    int32_t maxCtas = 48;
    int32_t spinNs = 16;
    bool mxfp4 = true;
};

//! Parameters for SM103 single-CTA decoupled-epoch EP=2 P2P wait.
struct Ep2P2pWaitParams
{
    uint8_t* localBase = nullptr;
    uint8_t* peerBase = nullptr;
    int64_t slotBytes = 0;
    int32_t spinNs = 16;
    bool autoAck = false;
    //! Expected uint32 epoch when >= 0 (traps if mismatched with wait_epoch + 1); -1 uses auto-increment.
    int64_t expectedEpoch = -1;
};

//! Parameters for SM103 single-CTA decoupled-epoch EP=2 P2P slot release.
struct Ep2P2pReleaseParams
{
    uint8_t* localBase = nullptr;
    uint8_t* peerBase = nullptr;
    int64_t slotBytes = 0;
    //! Expected uint32 epoch when >= 0 (traps if mismatched with rel_epoch + 1); -1 uses auto-increment.
    int64_t expectedEpoch = -1;
};

//! Parameters for SM103 lock-free 256-bit EP=2 NVLink-5 P2P exchange (AllGather / 1-way SendRecv).
struct Ep2P2pExchangeParams
{
    uint8_t const* remoteSrc = nullptr;
    int64_t remoteBytes = 0;
    uint8_t const* localSrc = nullptr;
    uint8_t* localDst = nullptr;
    int64_t localBytes = 0;
    uint8_t* recvDst = nullptr;
    int64_t recvBytes = 0;
    uint8_t* localBase = nullptr;
    uint8_t* peerBase = nullptr;
    int64_t slotBytes = 0;
    uint32_t* state = nullptr;
    int32_t pushCtas = kEp2MaxCtas;
    int32_t spinNs = 16;
    bool usePdl = true;
    uint64_t timeoutNs = 0; //!< Per-wait timeout in nanoseconds. Zero selects the Engram default.
};

//! Whether the SM103 Engram & EP=2 P2P kernels were compiled for and can run on the current device.
[[nodiscard]] bool isSm103Supported();

//! @brief Launch SM103 raw-int64 ADP hash exchange on @p stream.
//! @param params Peer buffer pointers, row/flag byte offsets, counts/state/ticket, and optional owned gathered
//! snapshot.
//! @param stream CUDA stream ordered before subsequent @ref runAdpOwnerPush calls in the same epoch.
void runAdpHashExchange(AdpHashExchangeParams const& params, cudaStream_t stream);

//! @brief Launch SM103 256-bit Grace C2C UVA Engram owner push on @p stream.
//! @param params Sharded FP8/MXFP4 table pointers, byte offsets into peer receive buffers, and epoch state.
//! @param stream CUDA stream ordered after @ref runAdpHashExchange for the same epoch.
void runAdpOwnerPush(AdpOwnerPushParams const& params, cudaStream_t stream);

//! @brief Launch SM103 single-CTA ADP receive wait on @p stream.
//! @param params Epoch state, peer pointers, layer flag byte base, and spin sleep interval in nanoseconds.
//! @param stream CUDA stream ordered before downstream consumers of the borrowed receive rows.
void runAdpReceiveWait(AdpReceiveWaitParams const& params, cudaStream_t stream);

//! @brief Launch SM103 1-ahead L2-prefetch fused Engram gate + mHC collapse + RMSNorm (+ optional MXFP8) on @p stream.
//! @param params 16B-aligned BF16/FP32 operands, optional 8B-aligned FP8 / 4B-aligned swizzled SF outputs, and valid
//! row count.
//! @param stream CUDA stream for execution.
void runFusedEngramGateCollapseNorm(FusedEngramGateCollapseNormParams const& params, cudaStream_t stream);

//! @brief Launch SM103 256-bit vectorized standalone Engram gate on @p stream.
//! @param params 32B-aligned BF16 hidden/kv/output pointers and 16B-aligned FP32 norm-weight product.
//! @param stream CUDA stream for execution.
void runEngramGate(EngramGateParams const& params, cudaStream_t stream);

//! @brief Launch SM103 fused packed lookup + direct EP=2 NVLink-5 peer write on @p stream.
//! @param params Table pointers, symmetric 2-slot peer bases (byte-sized), and epoch state; borrowed slot stays live
//! until @ref runEp2P2pRelease.
//! @param stream CUDA stream ordered before @ref runEp2P2pWait on the consumer stream.
void runEp2EngramLookupDirectP2p(Ep2EngramLookupDirectP2pParams const& params, cudaStream_t stream);

//! @brief Launch SM103 single-CTA decoupled-epoch EP=2 P2P wait on @p stream.
//! @param params Symmetric peer bases, slot byte stride, spin interval in nanoseconds, auto-ack flag, and optional
//! expected epoch.
//! @param stream CUDA stream ordered before reading borrowed peer slot bytes.
void runEp2P2pWait(Ep2P2pWaitParams const& params, cudaStream_t stream);

//! @brief Launch SM103 single-CTA decoupled-epoch EP=2 P2P slot release on @p stream.
//! @param params Symmetric peer bases, slot byte stride, and optional expected release epoch.
//! @param stream CUDA stream ordered after the final read of the borrowed peer slot.
void runEp2P2pRelease(Ep2P2pReleaseParams const& params, cudaStream_t stream);

//! @brief Launch SM103 lock-free 256-bit EP=2 NVLink-5 P2P exchange (copies remote bytes into owned @p recvDst) on @p
//! stream.
//! @param params Local/remote source and destination pointers, byte counts (<= slotBytes), symmetric peer bases, and
//! epoch state.
//! @param stream CUDA stream for execution.
void runEp2P2pExchangeV256(Ep2P2pExchangeParams const& params, cudaStream_t stream);

} // namespace kernels::engram

TRTLLM_NAMESPACE_END
