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

// SM103 zero-copy fused Engram lookup + direct EP=2 NVLink-5 peer write and
// lock-free 256-bit EP=2 NVLink-5 P2P exchange with decoupled producer/consumer
// epochs and 2-slot consumer-release back-pressure:
//   - state[0] (prod_epoch, uint32): owned exclusively by producer stream.
//   - state[1] (prod_cta_done, uint32): producer CTA arrival barrier.
//   - ctrl + 0..63   (ready_flags[16], uint32): 16-slot ring written by peer producer.
//   - ctrl + 64      (wait_epoch, uint32): owned exclusively by consumer wait.
//   - ctrl + 68      (rel_epoch, uint32): owned exclusively by consumer release.
//   - ctrl + 72      (unpack_cta_done, uint32): unpack CTA barrier.
//   - ctrl + 80      (cached_peer_base, uint64): cached peer pointer fallback.
//   - ctrl + 128     (ack_epoch, uint32, isolated 128B cache line): written by peer consumer
//                    release and polled by local producer (epoch > 2 => need = epoch - 2).

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/engramKernels/engramKernels.h"
#include "tensorrt_llm/kernels/engramKernels/engramPtxHelpers.cuh"

#include <algorithm>
#include <cstdint>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::engram
{

namespace
{

constexpr int64_t kOffReadyFlags = 0;     // uint32_t[16], 64 bytes (Cache Line 0a)
constexpr int64_t kOffWaitEpoch = 64;     // uint32_t (consumer wait only)
constexpr int64_t kOffRelEpoch = 68;      // uint32_t (consumer release only)
constexpr int64_t kOffUnpackCtaDone = 72; // uint32_t (unpack CTA barrier)
constexpr int64_t kOffCachedPeerPtr = 80; // uint64_t (peer base pointer)
constexpr int64_t kOffCreditArmed = 88;   // uint32_t (1 once two epochs have launched; wrap-safe)
constexpr int64_t kOffCreditCleared = 92; // uint32_t (epoch published by CTA 0 once credits clear)
constexpr int64_t kOffAckEpoch = 128;     // uint32_t (isolated Cache Line 1, written by peer)

constexpr int32_t kLookupDim = 256;
constexpr int32_t kLookupRowsPerWave = 64; // 1024 threads / 16 chunks
constexpr int32_t kLookupRpt = 4;
constexpr int32_t kLookupRowsPerIter = kLookupRowsPerWave * kLookupRpt;
constexpr int32_t kLookupScaleBytes = kLookupDim / kEngramSfBlockSize; // 8

#if !defined(PLACEHOLDER_KERNELS) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030

__device__ __forceinline__ void copyBytesV256(
    uint8_t const* __restrict__ src, uint8_t* __restrict__ dst, int64_t nbytes, int64_t tid, int64_t stride)
{
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31U) == 0U)
    {
        int64_t const nvec = nbytes >> 5;
        int64_t const stride4 = stride * 4;
        int64_t i = tid;
        for (; i + stride * 3 < nvec; i += stride4)
        {
            detail::U32x8 const v0 = detail::ldgNoAllocV8(src + (i << 5));
            detail::U32x8 const v1 = detail::ldgNoAllocV8(src + ((i + stride) << 5));
            detail::U32x8 const v2 = detail::ldgNoAllocV8(src + ((i + stride * 2) << 5));
            detail::U32x8 const v3 = detail::ldgNoAllocV8(src + ((i + stride * 3) << 5));
            detail::stgV8(dst + (i << 5), v0);
            detail::stgV8(dst + ((i + stride) << 5), v1);
            detail::stgV8(dst + ((i + stride * 2) << 5), v2);
            detail::stgV8(dst + ((i + stride * 3) << 5), v3);
        }
        for (; i < nvec; i += stride)
        {
            detail::U32x8 const v = detail::ldgNoAllocV8(src + (i << 5));
            detail::stgV8(dst + (i << 5), v);
        }
        int64_t const tailBase = nvec << 5;
        for (int64_t j = tailBase + tid; j < nbytes; j += stride)
        {
            dst[j] = src[j];
        }
    }
    else if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15U) == 0U)
    {
        int64_t const nvec = nbytes >> 4;
        for (int64_t i = tid; i < nvec; i += stride)
        {
            detail::U32x4 const v = detail::ldgNoAllocV4(src + (i << 4));
            detail::stgV4(dst + (i << 4), v);
        }
        int64_t const tailBase = nvec << 4;
        for (int64_t j = tailBase + tid; j < nbytes; j += stride)
        {
            dst[j] = src[j];
        }
    }
    else
    {
        for (int64_t i = tid; i < nbytes; i += stride)
        {
            dst[i] = src[i];
        }
    }
}

#endif // !defined(PLACEHOLDER_KERNELS) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030

// ============================================================================
// Kernel 1: Fused Engram Packed Lookup + Direct Zero-Copy NVLink-5 EP=2 Write
//   Supports both MXFP4 (exact E2M1->E4M3 widening) and MXFP8 (direct E4M3).
// ============================================================================
template <bool kMxfp4>
__launch_bounds__(1024, 1) __global__ void ep2EngramLookupDirectP2pKernel(uint8_t const* __restrict__ weight,
    uint8_t const* __restrict__ scale, int64_t const* __restrict__ ids, int64_t const* __restrict__ offsets,
    uint8_t* __restrict__ localBase, uint8_t* __restrict__ peerBase, int64_t slotBytes, uint32_t* __restrict__ state,
    int32_t totalTokens, int32_t r0Tokens, int32_t myRank, int32_t numHeads, int32_t headStart, int32_t localHeads,
    int32_t packedRowBytes, int32_t spinNs)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    constexpr int32_t kRowWeightBytes = kMxfp4 ? (kLookupDim / 2) : kLookupDim;

    int32_t const tid = threadIdx.x;
    int32_t const chunk = tid & 15;
    int32_t const waveRow = tid >> 4;
    int32_t const colE4m3 = chunk << 4;
    int32_t const colWeight = kMxfp4 ? (chunk << 3) : (chunk << 4);
    int32_t const valuesWidth = localHeads * kLookupDim;
    int64_t const numRows = static_cast<int64_t>(totalTokens) * localHeads;
    int64_t const step = static_cast<int64_t>(gridDim.x) * kLookupRowsPerIter;

    int32_t const myStartTok = (myRank == 0) ? 0 : r0Tokens;
    int32_t const myEndTok = (myRank == 0) ? r0Tokens : totalTokens;
    int32_t const myTokens = myEndTok - myStartTok;
    int32_t const peerTokens = totalTokens - myTokens;

    // Producer-only monotone epoch counter (state[0]); consumer never reads state[0].
    uint32_t const epoch = detail::ldAcqGpuU32(&state[0]) + 1U;
    uint8_t* const ctrlBase = localBase + 2 * slotBytes;
    if (epoch == 1U && blockIdx.x == 0 && tid == 0)
    {
        detail::stRlxGpuU64(
            reinterpret_cast<uint64_t*>(ctrlBase + kOffCachedPeerPtr), reinterpret_cast<uint64_t>(peerBase));
    }

    // 2-slot credit back-pressure: once two epochs have launched (kOffCreditArmed != 0,
    // remaining active across 32-bit epoch wrap), CTA 0 polls peer ack_epoch and local
    // rel_epoch (with bounded timeout) and broadcasts epoch via kOffCreditCleared so
    // remaining CTAs poll local L2 instead of issuing concurrent NVLink traffic.
    auto* const creditArmedPtr = reinterpret_cast<uint32_t*>(ctrlBase + kOffCreditArmed);
    if (detail::ldRlxGpuU32(creditArmedPtr) != 0U)
    {
        uint32_t const need = epoch - 2U;
        auto* const creditClearedPtr = reinterpret_cast<uint32_t*>(ctrlBase + kOffCreditCleared);
        if (tid == 0)
        {
            if (blockIdx.x == 0)
            {
                auto const* const myAck = reinterpret_cast<uint32_t const*>(ctrlBase + kOffAckEpoch);
                if (static_cast<int32_t>(detail::ldRlxSysU32(myAck) - need) < 0)
                {
                    uint64_t const startNs = detail::globalTimerNs();
                    while (static_cast<int32_t>(detail::ldRlxSysU32(myAck) - need) < 0)
                    {
                        if (detail::globalTimerNs() - startNs > detail::kEngramSpinTimeoutNs)
                        {
                            __trap();
                        }
                        detail::nanoSleep(spinNs);
                    }
                }
                static_cast<void>(detail::ldAcqSysU32(myAck));

                auto const* const localRel = reinterpret_cast<uint32_t const*>(ctrlBase + kOffRelEpoch);
                if (static_cast<int32_t>(detail::ldRlxGpuU32(localRel) - need) < 0)
                {
                    uint64_t const startNs = detail::globalTimerNs();
                    while (static_cast<int32_t>(detail::ldRlxGpuU32(localRel) - need) < 0)
                    {
                        if (detail::globalTimerNs() - startNs > detail::kEngramSpinTimeoutNs)
                        {
                            __trap();
                        }
                        detail::nanoSleep(spinNs);
                    }
                }
                static_cast<void>(detail::ldAcqGpuU32(localRel));
                detail::stRelGpuU32(creditClearedPtr, epoch);
            }
            else
            {
                if (detail::ldRlxGpuU32(creditClearedPtr) != epoch)
                {
                    uint64_t const startNs = detail::globalTimerNs();
                    while (detail::ldRlxGpuU32(creditClearedPtr) != epoch)
                    {
                        if (detail::globalTimerNs() - startNs > detail::kEngramSpinTimeoutNs)
                        {
                            __trap();
                        }
                        detail::nanoSleep(spinNs);
                    }
                }
                static_cast<void>(detail::ldAcqGpuU32(creditClearedPtr));
            }
        }
        __syncthreads();
    }

    uint32_t const slot = epoch & 1U;
    uint8_t* const peerDstBase = peerBase + static_cast<int64_t>(slot) * slotBytes
        + static_cast<int64_t>(myRank) * peerTokens * packedRowBytes;
    uint8_t* const localDstBase
        = localBase + static_cast<int64_t>(slot) * slotBytes + static_cast<int64_t>(myRank) * myTokens * packedRowBytes;

    for (int64_t start = static_cast<int64_t>(blockIdx.x) * kLookupRowsPerIter; start < numRows; start += step)
    {
        int64_t tblRow[kLookupRpt];
        int32_t tokArr[kLookupRpt];
        int32_t headArr[kLookupRpt];
#pragma unroll
        for (int j = 0; j < kLookupRpt; ++j)
        {
            int64_t const row = start + static_cast<int64_t>(j) * kLookupRowsPerWave + waveRow;
            if (row < numRows)
            {
                int32_t const tok = static_cast<int32_t>(row / localHeads);
                int32_t const hd = static_cast<int32_t>(row - static_cast<int64_t>(tok) * localHeads);
                tokArr[j] = tok;
                headArr[j] = hd;
                tblRow[j] = __ldg(&ids[static_cast<int64_t>(tok) * numHeads + (headStart + hd)]) + __ldg(&offsets[hd]);
            }
            else
            {
                tokArr[j] = -1;
                headArr[j] = 0;
                tblRow[j] = -1;
            }
        }

        // Issue all kLookupRpt Grace C2C host loads before widening/storing to maximize MLP.
        uint2 rawW4[kLookupRpt];
        detail::U32x4 rawW8[kLookupRpt];
        uint64_t rawSc[kLookupRpt];
#pragma unroll
        for (int j = 0; j < kLookupRpt; ++j)
        {
            if (tblRow[j] >= 0)
            {
                if constexpr (kMxfp4)
                {
                    rawW4[j] = detail::ldgNoAllocV2(weight + tblRow[j] * kRowWeightBytes + colWeight);
                }
                else
                {
                    rawW8[j] = detail::ldgNoAllocV4(weight + tblRow[j] * kRowWeightBytes + colWeight);
                }
                if (chunk == 0)
                {
                    rawSc[j] = detail::ldgNoAllocU64(scale + tblRow[j] * kLookupScaleBytes);
                }
            }
        }

        // Widen E2M1 -> E4M3 (when MXFP4) and write coalesced 16B data + 8B scales.
#pragma unroll
        for (int j = 0; j < kLookupRpt; ++j)
        {
            int32_t const tok = tokArr[j];
            if (tok >= 0)
            {
                int32_t const hd = headArr[j];
                detail::U32x4 outW;
                if constexpr (kMxfp4)
                {
                    outW.v[0] = detail::e2m1x4ToE4m3x4(rawW4[j].x & 0xFFFFU);
                    outW.v[1] = detail::e2m1x4ToE4m3x4(rawW4[j].x >> 16);
                    outW.v[2] = detail::e2m1x4ToE4m3x4(rawW4[j].y & 0xFFFFU);
                    outW.v[3] = detail::e2m1x4ToE4m3x4(rawW4[j].y >> 16);
                }
                else
                {
                    outW = rawW8[j];
                }

                uint8_t* rowPtr = nullptr;
                if (tok >= myStartTok && tok < myEndTok)
                {
                    rowPtr = localDstBase + static_cast<int64_t>(tok - myStartTok) * packedRowBytes;
                }
                else
                {
                    int32_t const peerTok = (myRank == 0) ? (tok - r0Tokens) : tok;
                    rowPtr = peerDstBase + static_cast<int64_t>(peerTok) * packedRowBytes;
                }

                detail::stgV4(rowPtr + hd * kLookupDim + colE4m3, outW);
                if (chunk == 0)
                {
                    *reinterpret_cast<uint64_t*>(rowPtr + valuesWidth + hd * kLookupScaleBytes) = rawSc[j];
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0)
    {
        __threadfence_system();
        uint32_t const done = detail::atomAcqRelGpuAddU32(&state[1], 1U) + 1U;
        if (done == static_cast<uint32_t>(gridDim.x))
        {
            if (epoch == 2U)
            {
                detail::stRlxGpuU32(creditArmedPtr, 1U);
            }
            detail::stRlxGpuU32(&state[1], 0U);
            detail::stRelGpuU32(&state[0], epoch);
            __threadfence_system();
            uint32_t* const peerFlag
                = reinterpret_cast<uint32_t*>(peerBase + 2 * slotBytes + kOffReadyFlags) + (epoch & 15U);
            detail::stRelSysU32(peerFlag, epoch);
        }
    }
#endif
}

// ============================================================================
// Kernel 2: Single-CTA Wait / Release Kernel (decoupled consumer epoch + PDL)
//   mode == 0: wait only
//   mode == 1: wait + auto_ack
//   mode == 2: release only
// ============================================================================
__launch_bounds__(32, 1) __global__
    void ep2P2pWaitKernel(uint8_t* __restrict__ localBase, uint8_t* __restrict__ peerBase, int64_t slotBytes,
        int32_t spinNs, int32_t mode, int64_t expectedEpoch, uint64_t timeoutNs)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    if (threadIdx.x == 0)
    {
        uint8_t* const ctrlBase = localBase + 2 * slotBytes;
        if (mode == 2)
        {
            auto* const relPtr = reinterpret_cast<uint32_t*>(ctrlBase + kOffRelEpoch);
            uint32_t const nextRel = detail::ldRlxGpuU32(relPtr) + 1U;
            if (expectedEpoch >= 0 && nextRel != static_cast<uint32_t>(expectedEpoch))
            {
                // Release epoch mismatch (e.g., duplicate or out-of-order release); trap loudly
                // rather than publishing credit for an unconsumed epoch.
                __trap();
            }
            uint32_t const epoch = (expectedEpoch >= 0) ? static_cast<uint32_t>(expectedEpoch) : nextRel;
            __threadfence_system();
            detail::stRelGpuU32(relPtr, epoch);
            uint8_t* pbase = peerBase;
            if (pbase == nullptr)
            {
                pbase = reinterpret_cast<uint8_t*>(
                    detail::ldRlxGpuU64(reinterpret_cast<uint64_t const*>(ctrlBase + kOffCachedPeerPtr)));
            }
            if (pbase != nullptr)
            {
                auto* const peerAck = reinterpret_cast<uint32_t*>(pbase + 2 * slotBytes + kOffAckEpoch);
                detail::stRelSysU32(peerAck, epoch);
            }
        }
        else
        {
            auto* const waitPtr = reinterpret_cast<uint32_t*>(ctrlBase + kOffWaitEpoch);
            uint32_t const epoch = detail::ldRlxGpuU32(waitPtr) + 1U;
            if (expectedEpoch >= 0 && epoch != static_cast<uint32_t>(expectedEpoch))
            {
                // A staged launch was dropped between enqueue and wait; trap loudly
                // rather than returning a view aliased to an unwritten slot.
                __trap();
            }
            auto const* const myFlag = reinterpret_cast<uint32_t const*>(ctrlBase + kOffReadyFlags) + (epoch & 15U);
            if (static_cast<int32_t>(detail::ldRlxSysU32(myFlag) - epoch) < 0)
            {
                uint64_t const startNs = detail::globalTimerNs();
                while (static_cast<int32_t>(detail::ldRlxSysU32(myFlag) - epoch) < 0)
                {
                    if (detail::globalTimerNs() - startNs > timeoutNs)
                    {
                        __trap();
                    }
                    detail::nanoSleep(spinNs);
                }
            }
            static_cast<void>(detail::ldAcqSysU32(myFlag));
            __threadfence_system();
            detail::stRelGpuU32(waitPtr, epoch);
            if (mode == 1)
            {
                auto* const relPtr = reinterpret_cast<uint32_t*>(ctrlBase + kOffRelEpoch);
                detail::stRelGpuU32(relPtr, epoch);
                uint8_t* pbase = peerBase;
                if (pbase == nullptr)
                {
                    pbase = reinterpret_cast<uint8_t*>(
                        detail::ldRlxGpuU64(reinterpret_cast<uint64_t const*>(ctrlBase + kOffCachedPeerPtr)));
                }
                if (pbase != nullptr)
                {
                    auto* const peerAck = reinterpret_cast<uint32_t*>(pbase + 2 * slotBytes + kOffAckEpoch);
                    detail::stRelSysU32(peerAck, epoch);
                }
            }
        }
    }
    // Sync all 32 threads before firing PDL so threads 1..31 cannot launch dependents early.
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ============================================================================
// Kernel 3: Lock-Free 256-Bit ILP-4 EP=2 NVLink-5 P2P Push & Unpack
// ============================================================================
__launch_bounds__(256, 4) __global__ void ep2P2pPushKernel(uint8_t const* __restrict__ remoteSrc, int64_t remoteBytes,
    uint8_t const* __restrict__ localSrc, uint8_t* __restrict__ localDst, int64_t localBytes,
    uint8_t* __restrict__ localBase, uint8_t* __restrict__ peerBase, int64_t slotBytes, uint32_t* __restrict__ state,
    int32_t spinNs, uint64_t timeoutNs)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    uint32_t const epoch = detail::ldAcqGpuU32(&state[0]) + 1U;
    uint8_t* const ctrlBase = localBase + 2 * slotBytes;
    auto* const creditArmedPtr = reinterpret_cast<uint32_t*>(ctrlBase + kOffCreditArmed);
    if (detail::ldRlxGpuU32(creditArmedPtr) != 0U)
    {
        uint32_t const need = epoch - 2U;
        auto* const creditClearedPtr = reinterpret_cast<uint32_t*>(ctrlBase + kOffCreditCleared);
        if (threadIdx.x == 0)
        {
            if (blockIdx.x == 0)
            {
                auto const* const myAck = reinterpret_cast<uint32_t const*>(ctrlBase + kOffAckEpoch);
                if (static_cast<int32_t>(detail::ldRlxSysU32(myAck) - need) < 0)
                {
                    uint64_t const startNs = detail::globalTimerNs();
                    while (static_cast<int32_t>(detail::ldRlxSysU32(myAck) - need) < 0)
                    {
                        if (detail::globalTimerNs() - startNs > timeoutNs)
                        {
                            __trap();
                        }
                        detail::nanoSleep(spinNs);
                    }
                }
                static_cast<void>(detail::ldAcqSysU32(myAck));
                detail::stRelGpuU32(creditClearedPtr, epoch);
            }
            else
            {
                if (detail::ldRlxGpuU32(creditClearedPtr) != epoch)
                {
                    uint64_t const startNs = detail::globalTimerNs();
                    while (detail::ldRlxGpuU32(creditClearedPtr) != epoch)
                    {
                        if (detail::globalTimerNs() - startNs > timeoutNs)
                        {
                            __trap();
                        }
                        detail::nanoSleep(spinNs);
                    }
                }
                static_cast<void>(detail::ldAcqGpuU32(creditClearedPtr));
            }
        }
        __syncthreads();
    }

    uint32_t const slot = epoch & 1U;
    int64_t const tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    if (remoteBytes > 0)
    {
        uint8_t* const peerDst = peerBase + static_cast<int64_t>(slot) * slotBytes;
        copyBytesV256(remoteSrc, peerDst, remoteBytes, tid, stride);
    }
    if (localBytes > 0 && localSrc != localDst)
    {
        copyBytesV256(localSrc, localDst, localBytes, tid, stride);
    }

    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence_system();
        uint32_t const done = detail::atomAcqRelGpuAddU32(&state[1], 1U) + 1U;
        if (done == static_cast<uint32_t>(gridDim.x))
        {
            if (epoch == 2U)
            {
                detail::stRlxGpuU32(creditArmedPtr, 1U);
            }
            detail::stRlxGpuU32(&state[1], 0U);
            detail::stRelGpuU32(&state[0], epoch);
            __threadfence_system();
            uint32_t* const peerFlag
                = reinterpret_cast<uint32_t*>(peerBase + 2 * slotBytes + kOffReadyFlags) + (epoch & 15U);
            detail::stRelSysU32(peerFlag, epoch);
        }
    }
#endif
}

__launch_bounds__(256, 2) __global__ void ep2P2pUnpackKernel(uint8_t* __restrict__ localBase,
    uint8_t* __restrict__ peerBase, int64_t slotBytes, uint8_t* __restrict__ recvDst, int64_t recvBytes)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
    __trap();
#else
    cudaGridDependencySynchronize();
    if (recvBytes <= 0)
    {
        return;
    }
    uint8_t* const ctrlBase = localBase + 2 * slotBytes;
    uint32_t const epoch = detail::ldAcqGpuU32(reinterpret_cast<uint32_t const*>(ctrlBase + kOffWaitEpoch));
    uint32_t const slot = epoch & 1U;
    uint8_t const* const src = localBase + static_cast<int64_t>(slot) * slotBytes;
    int64_t const tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    copyBytesV256(src, recvDst, recvBytes, tid, stride);

    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence_system();
        auto* const donePtr = reinterpret_cast<uint32_t*>(ctrlBase + kOffUnpackCtaDone);
        uint32_t const done = detail::atomAcqRelGpuAddU32(donePtr, 1U) + 1U;
        if (done == static_cast<uint32_t>(gridDim.x))
        {
            detail::stRlxGpuU32(donePtr, 0U);
            detail::stRelGpuU32(reinterpret_cast<uint32_t*>(ctrlBase + kOffRelEpoch), epoch);
            auto* const peerAck = reinterpret_cast<uint32_t*>(peerBase + 2 * slotBytes + kOffAckEpoch);
            detail::stRelSysU32(peerAck, epoch);
        }
    }
#endif
}

} // namespace

void runEp2EngramLookupDirectP2p(Ep2EngramLookupDirectP2pParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSm103Supported(), "SM103 EP=2 Engram direct P2P lookup requires SM103");
    int64_t const numRows = static_cast<int64_t>(params.totalTokens) * params.localHeads;
    int32_t grid = static_cast<int32_t>((numRows + kLookupRowsPerIter - 1) / kLookupRowsPerIter);
    grid = std::max<int32_t>(grid, 1);
    // Cap CTAs at kEp2MaxCtas so consumer wait/release always has SM headroom.
    int32_t const effMaxCtas = (params.maxCtas > 0) ? std::min<int32_t>(params.maxCtas, kEp2MaxCtas) : kEp2MaxCtas;
    grid = std::min<int32_t>(grid, effMaxCtas);

    if (params.mxfp4)
    {
        ep2EngramLookupDirectP2pKernel<true><<<grid, 1024, 0, stream>>>(params.weight, params.scale, params.ids,
            params.offsets, params.localBase, params.peerBase, params.slotBytes, params.state, params.totalTokens,
            params.r0Tokens, params.myRank, params.numHeads, params.headStart, params.localHeads, params.packedRowBytes,
            params.spinNs);
    }
    else
    {
        ep2EngramLookupDirectP2pKernel<false><<<grid, 1024, 0, stream>>>(params.weight, params.scale, params.ids,
            params.offsets, params.localBase, params.peerBase, params.slotBytes, params.state, params.totalTokens,
            params.r0Tokens, params.myRank, params.numHeads, params.headStart, params.localHeads, params.packedRowBytes,
            params.spinNs);
    }
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void runEp2P2pWait(Ep2P2pWaitParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSm103Supported(), "SM103 EP=2 P2P wait requires SM103");
    ep2P2pWaitKernel<<<1, 32, 0, stream>>>(params.localBase, params.peerBase, params.slotBytes, params.spinNs,
        params.autoAck ? 1 : 0, params.expectedEpoch, detail::kEngramSpinTimeoutNs);
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void runEp2P2pRelease(Ep2P2pReleaseParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSm103Supported(), "SM103 EP=2 P2P release requires SM103");
    ep2P2pWaitKernel<<<1, 32, 0, stream>>>(
        params.localBase, params.peerBase, params.slotBytes, 0, 2, params.expectedEpoch, detail::kEngramSpinTimeoutNs);
    TLLM_CUDA_CHECK(cudaGetLastError());
}

void runEp2P2pExchangeV256(Ep2P2pExchangeParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(isSm103Supported(), "SM103 EP=2 P2P exchange requires SM103");
    int64_t const maxPush = std::max(params.remoteBytes, params.localBytes);
    int32_t nPush = (params.pushCtas > 0) ? std::min<int32_t>(params.pushCtas, kEp2MaxCtas) : kEp2MaxCtas;
    if (maxPush == 0)
    {
        nPush = 1;
    }
    else
    {
        int64_t const need = std::max<int64_t>(1, (maxPush + (256 * 32) - 1) / (256 * 32));
        if (need < nPush)
        {
            nPush = static_cast<int32_t>(need);
        }
    }

    uint64_t const timeoutNs = params.timeoutNs == 0 ? detail::kEngramSpinTimeoutNs : params.timeoutNs;
    ep2P2pPushKernel<<<nPush, 256, 0, stream>>>(params.remoteSrc, params.remoteBytes, params.localSrc, params.localDst,
        params.localBytes, params.localBase, params.peerBase, params.slotBytes, params.state, params.spinNs, timeoutNs);
    TLLM_CUDA_CHECK(cudaGetLastError());

    bool const hasUnpack = (params.recvBytes > 0 && params.recvDst != nullptr);
    ep2P2pWaitKernel<<<1, 32, 0, stream>>>(
        params.localBase, params.peerBase, params.slotBytes, params.spinNs, hasUnpack ? 0 : 1, -1, timeoutNs);
    TLLM_CUDA_CHECK(cudaGetLastError());

    if (hasUnpack)
    {
        int32_t nUnpack = (params.pushCtas > 0) ? std::min<int32_t>(params.pushCtas, kEp2MaxCtas) : kEp2MaxCtas;
        int64_t const need = std::max<int64_t>(1, (params.recvBytes + (256 * 32) - 1) / (256 * 32));
        if (need < nUnpack)
        {
            nUnpack = static_cast<int32_t>(need);
        }
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(static_cast<unsigned int>(nUnpack), 1U, 1U);
        cfg.blockDim = dim3(256U, 1U, 1U);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        if (params.usePdl)
        {
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
        }
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, ep2P2pUnpackKernel, params.localBase, params.peerBase,
            params.slotBytes, params.recvDst, params.recvBytes));
    }
}

} // namespace kernels::engram

TRTLLM_NAMESPACE_END
