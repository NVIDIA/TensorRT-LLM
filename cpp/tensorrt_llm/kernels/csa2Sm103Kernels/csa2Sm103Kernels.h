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

constexpr int kPrefixDescWidth = 5;

/// Parameters for the SM103 prefill prefix-key gather kernel.
struct PrefixGatherParams
{
    /// Packed index-cache pages as uint32 words, 64*17 words per 64-key page:
    /// words [0, 64*16) hold 64 contiguous 16-word packed FP4 keys (row*16 + 0..15)
    /// and footer words [64*16, 64*17) hold the 64 per-key UE8M0 scale words (64*16 + row).
    uint32_t const* pages;
    int32_t const* table;       ///< Request-to-physical page table [tableRows, columns].
    int32_t const* descriptors; ///< Piece descriptors [pieces, kPrefixDescWidth].
    void const* visible;        ///< Per-query visible key lengths (int32 or int64).
    uint32_t* keysOut;          ///< Output packed FP4 keys [totalKeys, 16] uint32 words.
    int32_t* scalesOut;         ///< Output per-key UE8M0 scale words [totalKeys].
    int32_t* rowsOut;           ///< Output per-row bounds [kPrefixDescWidth, rows].
    uint8_t* validOut;          ///< Output per-key validity mask [totalKeys].
    int32_t pieces;             ///< Number of descriptor pieces.
    int32_t tableRows;          ///< Number of rows in ``table``.
    int32_t columns;            ///< Number of columns in ``table``.
    int32_t pageSize;           ///< Logical tokens per cache page.
    int32_t rows;               ///< Number of query rows in ``rowsOut``.
    int64_t tableStride;        ///< Row stride of ``table`` in elements.
    int64_t maxPositions;       ///< Exclusive upper bound on logical key positions.
    int64_t capacity;           ///< Total logical key rows backed by ``pages``.
    int64_t totalKeys;          ///< Total output keys in ``keysOut``.
    int64_t visibleLen;         ///< Number of elements in ``visible``.
    bool visibleInt32;          ///< True when ``visible`` is int32, false for int64.
};

/// Parameters for SM103 worklist-driven shared-bank compaction.
struct SharedCompactWorklistParams
{
    uint8_t const* mainPool; ///< Packed NVFP4 MAIN cache pool [mainCapacity, kMainRowBytes].
    void const* mainLogical; ///< Per-query MAIN logical indices [count, mainWidth].
    int64_t const* swaSlots; ///< Per-query SWA physical slots [count, swaWidth].
    /// Optional premapped MAIN physical slots [count, mainWidth]; must agree with
    /// ``SharedDecodeWorklistParams::mainPages`` because worklist overflow rescans through ``mainPages``.
    int64_t const* mainSlots;
    /// Per-request/per-query int64 buffers: [0]=queryRequests, [1]=swaFirst, [2]=swaFloors,
    /// [3]=swaOffsets, [4]=mainOffsets, [5]=visibleLengths.
    int64_t const* p64[6];
    int32_t const* positions; ///< Per-query token positions [count].
    int32_t const* table;     ///< MAIN page table [tableRows, tableCols].
    int64_t* swaStarts;       ///< Output per-request SWA window starts [d[5]].
    int32_t* selected;        ///< Shared bank selection/scale-fold array [d[0]].
    int32_t* indices;         ///< Output compacted bank row indices [count, d[6]].
    int32_t* lengths;         ///< Output compacted row counts per query [count].
    int32_t* wl[3];           ///< Worklist buffers: [0]=wlRows, [1]=wlSlots, [2]=wlMeta[4].
    /// Geometry dimensions: [0]=bankRows, [1]=mainBase, [2]=swaCapacity, [3]=mainPageSize,
    /// [4]=maxPositions, [5]=numRequests, [6]=indexCapacity, [7]=swaWindow.
    int64_t d[8];
    int64_t swaRs;        ///< Row stride of ``swaSlots`` in elements.
    int64_t swaCs;        ///< Column stride of ``swaSlots`` in elements.
    int64_t mainRs;       ///< Row stride of ``mainLogical`` in elements.
    int64_t mainCs;       ///< Column stride of ``mainLogical`` in elements.
    int64_t slotRs;       ///< Row stride of ``mainSlots`` in elements.
    int64_t slotCs;       ///< Column stride of ``mainSlots`` in elements.
    int64_t mainCapacity; ///< Row capacity of ``mainPool``.
    int64_t mainStride;   ///< Row stride of ``mainPool`` in bytes.
    int64_t tableStride;  ///< Row stride of ``table`` in elements.
    int32_t wlCap;        ///< Element capacity of ``wl[0]`` and ``wl[1]``.
    int32_t count;        ///< Number of query rows to compact.
    int32_t swaWidth;     ///< Column width of ``swaSlots``.
    int32_t mainWidth;    ///< Column width of ``mainLogical``.
    int32_t tableRows;    ///< Number of rows in ``table``.
    int32_t tableCols;    ///< Number of columns in ``table``.
    bool reuseMain;       ///< Preserve prior MAIN selection marks and worklist entries.
    bool premapped;       ///< Read physical slots from ``mainSlots`` instead of ``table``.
    bool logicalInt64;    ///< True when ``mainLogical`` is int64, false for int32.
};

/// Parameters for SM103 worklist-driven shared-bank FP8 decoding.
struct SharedDecodeWorklistParams
{
    uint8_t const* swaPool;   ///< Packed SWA FP8 cache pool [swaCapacity, kSwaRowBytes].
    uint8_t const* mainPool;  ///< Packed NVFP4 MAIN cache pool [mainCapacity, kMainRowBytes].
    int32_t const* swaPages;  ///< SWA page table [d[3], swaPageCols].
    int32_t const* mainPages; ///< MAIN page table [d[3], mainPageCols].
    int32_t const* selected;  ///< Shared bank selection/scale-fold array [rows].
    int32_t const* wlRows;    ///< Worklist bank row indices [wlCap].
    int32_t const* wlSlots;   ///< Worklist MAIN physical slots [wlCap].
    int64_t const* p64[3];    ///< Int64 vectors: [0]=swaStarts, [1]=swaOffsets, [2]=mainOffsets.
    float const* sc[3];       ///< Scalar FP32 scales: [0]=kvQuant, [1]=qDequant, [2]=kvDequant.
    int32_t* wlMeta;          ///< Worklist metadata [4]: count, decoded[0], decoded[1], overflow.
    int32_t* mainScales;      ///< Cached MAIN scale bit patterns [2] indexed by parity.
    uint8_t* bank;            ///< Output FP8 shared KV bank [rows, kHeadDim].
    float* bmm1Scale;         ///< Output attention BMM1 scales [2] (natural and log2e).
    float* bmm2Scale;         ///< Output attention BMM2 dequant scale [1].
    uint32_t* counter;        ///< Output prepared counter reset to zero [1].
    /// Geometry/flags: [0]=mainBase, [1]=swaPageSize, [2]=mainPageSize,
    /// [3]=numRequests, [4]=reuseFlag, [5]=parity.
    int64_t d[6];
    int64_t swaCapacity;    ///< Row capacity of ``swaPool``.
    int64_t swaStride;      ///< Row stride of ``swaPool`` in bytes.
    int64_t mainCapacity;   ///< Row capacity of ``mainPool``.
    int64_t mainStride;     ///< Row stride of ``mainPool`` in bytes.
    int64_t swaPageStride;  ///< Row stride of ``swaPages`` in elements.
    int64_t mainPageStride; ///< Row stride of ``mainPages`` in elements.
    int32_t rows;           ///< Total rows in ``bank``.
    int32_t swaPageCols;    ///< Number of columns in ``swaPages``.
    int32_t mainPageCols;   ///< Number of columns in ``mainPages``.
    int32_t wlCap;          ///< Element capacity of ``wlRows`` and ``wlSlots``.
    float softmaxScale;     ///< Attention softmax scale folded into ``bmm1Scale``.
};

/// Return whether SM103 CSA2 auxiliary kernels are compiled and runnable on the current GPU.
bool isAuxSupported();

//! Rotate and pack BF16 index queries [tokens, 32, 128] into E2M1 data and UE8M0 scales.
void runIndexRopePack(void const* query, int32_t const* positions, float const* cosSin, int64_t numPositions,
    void* packed, uint8_t* scales, int32_t tokens, cudaStream_t stream);

/// Gather packed compressed prefix keys, scales, validity masks, and query-row bounds on SM103.
void runPrefixGather(PrefixGatherParams const& params, cudaStream_t stream);

/// Clear selection state and compact active SWA/MAIN bank indices and MAIN worklist on SM103.
void runSharedCompactWorklist(SharedCompactWorklistParams const& params, cudaStream_t stream);

/// Decode active SWA rows and worklist-recorded MAIN rows into an FP8 shared KV bank on SM103.
void runSharedDecodeWorklist(SharedDecodeWorklistParams const& params, cudaStream_t stream);

/// Gather selected BF16 rows of width 512 and apply single-rounding FP32 RMSNorm on SM103.
void runGatherRmsNormBf16D512(void const* src, void const* indices, bool indicesInt64, void const* weight, void* out,
    int64_t outRows, int64_t srcRows, int64_t srcRowStride, float eps, cudaStream_t stream);

} // namespace kernels::csa2Sm103

TRTLLM_NAMESPACE_END
