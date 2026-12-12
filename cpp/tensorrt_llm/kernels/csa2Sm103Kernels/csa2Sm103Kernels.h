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

//! Local query head count served by the SM103 TP8 H8 sparse decode kernel.
constexpr int kH8Heads = 8;
//! Attention head dimension (448 NoPE + 64 RoPE).
constexpr int kHeadDim = 512;
//! Packed SWA row byte width (512 E4M3 values + 16 UE8M0 scales).
constexpr int kSwaRowBytes = 528;
//! Packed main KV row byte width (256 packed E2M1 bytes + 32 E4M3 scales).
constexpr int kMainRowBytes = 288;
//! Shared-memory BF16 row stride in bytes (512 BF16 elements + 16 B bank shift).
constexpr int kH8KeyRowBytes = 1040;

//! Bitmask flags for H8SparseDecodeParams::flags.
constexpr uint32_t kH8FlagMapped = 1U << 0;      //!< Map logical main positions via page table.
constexpr uint32_t kH8FlagSwaI64 = 1U << 1;      //!< SWA indices use int64_t instead of int32_t.
constexpr uint32_t kH8FlagMainI64 = 1U << 2;     //!< Main indices use int64_t instead of int32_t.
constexpr uint32_t kH8FlagQRope = 1U << 3;       //!< Apply forward GPT-J RoPE to Q in SMEM.
constexpr uint32_t kH8FlagORope = 1U << 4;       //!< Apply inverse GPT-J RoPE to output.
constexpr uint32_t kH8FlagSwaVec16 = 1U << 5;    //!< SWA pool base and row stride are 16 B aligned.
constexpr uint32_t kH8FlagMainVec8 = 1U << 6;    //!< Main pool base and row stride are 8 B aligned.
constexpr uint32_t kH8FlagUsePdl = 1U << 7;      //!< Launch with programmatic dependent launch.
constexpr uint32_t kH8FlagInputsReady = 1U << 8; //!< Q and SWA indices are ready before PDL wait.
constexpr uint32_t kH8FlagMainReady = 1U << 9;   //!< Main rows/selections are ready before PDL wait.
constexpr uint32_t kH8FlagPlainEdge = 1U << 10;  //!< Preceding launch has no PDL release edge.

//! Launch parameters for the SM103 8-head CSA2 sparse decode attention kernel.
struct H8SparseDecodeParams
{
    uint16_t const* q{nullptr};         //!< Contiguous BF16 query [rows, 8, 512].
    uint8_t const* swaPool{nullptr};    //!< Packed uint8 SWA cache pool [swaCap, 528].
    uint8_t const* mainPool{nullptr};   //!< Optional packed uint8 main cache pool [mainCap, 288].
    uint8_t const* rowsIn{nullptr};     //!< Optional pre-decoded main BF16 row images [rows, 512 * 1040].
    void const* swaIndices{nullptr};    //!< SWA slot indices [rows, 128] (int32 or int64).
    void const* mainIndices{nullptr};   //!< Optional main indices [rows, 512] (int32 or int64).
    int32_t const* table{nullptr};      //!< Optional logical-to-physical page table [tableRows, tableCols].
    int32_t const* qPositions{nullptr}; //!< Optional int32 token positions [rows] for RoPE.
    int64_t const* requests{nullptr};   //!< Optional int64 request indices [rows] for mapped main lookup.
    int64_t const* visible{nullptr};    //!< Optional int64 visible lengths [rows] for mapped main lookup.
    float const* sink{nullptr};         //!< FP32 attention sinks [8].
    float const* qCosSin{nullptr};      //!< FP32 GPT-J cos/sin table [maxPos, 64].
    uint16_t* out{nullptr};             //!< Contiguous BF16 output [rows, 8, 512] when !outMxfp8.
    uint8_t* outFp8{nullptr};           //!< Contiguous E4M3 output [1, rows, 4096] when outMxfp8.
    uint8_t* outSf{nullptr};            //!< Swizzled UE8M0 scales [sfRows * 128] when outMxfp8.
    uint8_t* rowsOut{nullptr};          //!< Optional exported decoded main row images [rows, 512 * 1040].
    int64_t* slotsOut{nullptr};         //!< Optional exported physical main slots [rows, 512].
    int64_t swaStride{0};               //!< Byte stride between rows of swaPool.
    int64_t mainStride{0};              //!< Byte stride between rows of mainPool.
    int64_t swaIdxStride{0};            //!< Element stride between rows of swaIndices.
    int64_t mainIdxStride{0};           //!< Element stride between rows of mainIndices.
    int64_t tableStride{0};             //!< Element stride between rows of table.
    int64_t pageSize{1};                //!< Logical tokens per main KV page.
    int64_t maxPositions{0};            //!< Exclusive upper bound on valid logical positions.
    int64_t swaCap{0};                  //!< Row capacity of swaPool.
    int64_t mainCap{0};                 //!< Row capacity of mainPool.
    int32_t rows{0};                    //!< Query batch size (1..64 in direct decode).
    int32_t sfRows{0};                  //!< Padded scale-factor rows ceil(rows / 128) * 128.
    int32_t swaWidth{0};                //!< SWA key width (must be 128).
    int32_t mainWidth{0};               //!< Main key width (0 or 512).
    int32_t tableRows{0};               //!< Number of rows in table.
    int32_t tableCols{0};               //!< Number of columns in table.
    float scaleLog2{0.0F};              //!< Attention logit scale multiplied by log2(e).
    uint32_t flags{0};                  //!< Bitmask of kH8Flag* options.
    bool outMxfp8{false};               //!< Write fused inverse-RoPE MXFP8 output instead of BF16.
};

//! Returns true when the current device is SM103 and all H8 kernel variants fit dynamic shared memory.
bool isSupported();

//! Launches the SM103 8-head CSA2 sparse decode attention kernel on stream.
void runH8SparseDecode(H8SparseDecodeParams const& params, cudaStream_t stream);

//! Launches the SM103 low-M PDL RMSNorm-MXFP8 (N=1280) or InvRoPE-MXFP8 (N=4096) kernel on stream.
void runLowMMxfp8(bool isNorm1280, void const* x, void const* weight, int32_t const* positions, float const* cosSin,
    void* yOpt, uint8_t* qOut, uint8_t* sOut, int32_t numRows, int64_t strideXm, float eps, bool enablePdl,
    cudaStream_t stream);

} // namespace kernels::csa2Sm103

TRTLLM_NAMESPACE_END
