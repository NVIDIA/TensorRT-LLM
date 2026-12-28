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

namespace kernels::csa2Indexer
{

//! Bitwise-exact SM103 (GB300) CSA2 sparse indexer, Top-K, metadata, and KV staging suite.
//!
//! Callers check isSupported() before dispatch and otherwise use CuTe DSL or PyTorch.
//! The AOT paged scorer uses sparsePagedMqaSupported() and falls back to DeepGEMM.

constexpr int kSparseTopkWidth = 16384;
constexpr int kSparseTopkK = 512;
constexpr int kReindexMaxRows = 48;
constexpr int kReindexWidth = 16384;
constexpr int kReindexTopK = 512;
constexpr int kReindexHeads = 32;
constexpr int kIndexPageRows = 64;

constexpr int kBlockSelectTopK = 512;
constexpr int kBlockSelectPublishK = 2048;
constexpr int kBlockSelectMaxWidth = 1 << 20;

struct BlockSelectParams
{
    float const* logits;     //!< FP32 scores, [rows, width], 16-byte aligned.
    float const* maxima;     //!< FP32 maxima per 32 columns, 16-byte aligned.
    uint8_t const* valid;    //!< Backed-page flag per 64 columns.
    int32_t const* visible;  //!< Contiguous visible position count per row.
    int32_t* output;         //!< 512 ascending positions per row, padded with -1.
    int32_t* published;      //!< Optional published positions, [rows, publishedWidth].
    int32_t* sparseIds;      //!< Optional published 8-position block IDs.
    int32_t* sparseCounts;   //!< Optional count of published positions per row, excluding padding.
    int64_t logitsStride;    //!< Logit row stride in elements.
    int64_t maximaStride;    //!< Maxima row stride in elements.
    int64_t validStride;     //!< Page flag row stride in elements.
    int64_t outputStride;    //!< Selection row stride in elements.
    int64_t publishedStride; //!< Publication row stride in elements.
    int64_t sparseStride;    //!< Published block ID row stride in elements.
    int32_t rows;            //!< Number of queries.
    int32_t width;           //!< Number of allocated logit columns.
    int32_t publishedWidth;  //!< Number of allocated publication columns, or 0.
    bool enablePdl;          //!< Wait for the scorer and trigger dependents through PDL.
};

//! Select exact FP32 positions with optional 8-position candidate publication on SM103.
void runBlockSelect(BlockSelectParams const& params, cudaStream_t stream);

constexpr int kCandBucketedTopkMaxWidth = 4096;

struct CandBucketedTopkParams
{
    float const* logits;    //!< FP32 scores with contiguous columns.
    bool const* validPages; //!< One flag per 64-column page.
    int32_t const* visible; //!< Visible column count per row.
    int32_t* out;           //!< Ascending selected columns with -1 padding.
    int64_t logitStride;    //!< Score row stride in elements.
    int64_t validStride;    //!< Page-mask row stride in elements.
    int64_t outStride;      //!< Output row stride in elements.
    int32_t rows;           //!< Number of query rows.
    int32_t width;          //!< Score columns per row.
    int32_t topK;           //!< Output width.
    bool enablePdl;         //!< Enable programmatic dependent launch.
};

//! Select exact FP32 Top-K over backed, visible columns, in ascending column order.
void runCandBucketedTopk(CandBucketedTopkParams const& params, cudaStream_t stream);

struct SparsePagedMqaParams
{
    uint8_t const* q;        //!< Packed FP4 queries.
    int32_t const* scales;   //!< Packed query scales.
    uint16_t const* weights; //!< BF16 head weights.
    uint8_t const* pages;    //!< Packed FP4 key pages with scales.
    uint8_t const* schedule; //!< DeepGEMM paged sparse schedule.
    uint16_t* logits;        //!< BF16 output scores.
    uint32_t* tailCursor;    //!< Zeroed for each launch.
    int32_t rows;            //!< Number of query rows.
    int32_t logitsStride;    //!< Output row stride in elements.
    int32_t pageStride;      //!< Bytes between pages.
    int32_t blocks;          //!< Maximum number of 8-token candidate blocks per row.
    int64_t weightStride;    //!< Weight row stride in elements.
    bool enablePdl;          //!< Enable programmatic dependent launch.
};

//! Whether this SM103 build includes the DeepGEMM-based AOT paged scorer.
bool sparsePagedMqaSupported();

//! Byte count of the pinned DeepGEMM schedule for the validated scorer geometry.
int64_t sparsePagedMqaScheduleBytes(int64_t rows, int64_t blocks, int64_t numSms);

//! Score an existing DeepGEMM schedule without changing the MMA or reduction.
void runSparsePagedMqa(SparsePagedMqaParams const& params, int32_t numSms, cudaStream_t stream);

struct SparseTopkBlocksParams
{
    uint16_t const* logits{nullptr};      //!< BF16 [rows, 16384], 32-B aligned, stride % 16 == 0.
    int32_t const* counts{nullptr};       //!< int32 [rows], contiguous.
    int32_t const* sparseBlocks{nullptr}; //!< int32 [rows, >= 2048], unit inner stride.
    int32_t* out{nullptr};                //!< int32 [rows, 512], 16-B aligned, stride % 4 == 0.
    int64_t logitStride{0};
    int64_t blkStride{0};
    int64_t outStride{0};
    int32_t rows{0};
    bool enablePdl{false};
};

struct MappedRadixTopkParams
{
    uint16_t const* scores{nullptr};   //!< BF16 [rows, width], 16-B aligned, width <= 16384, width % 8 == 0.
    int32_t const* counts{nullptr};    //!< int32 [rows], contiguous.
    int32_t const* positions{nullptr}; //!< int32 [rows, >= width], unit inner stride.
    int32_t* out{nullptr};             //!< int32 [rows, 512], contiguous.
    int64_t scoreStride{0};
    int64_t posStride{0};
    int32_t rows{0};
    int32_t width{0};
    int32_t topK{0};
    bool enablePdl{false};
};

struct PreMqaMetadataParams
{
    int32_t const* table{nullptr};     //!< int32 [requestCount, sourcePages].
    int64_t const* tokenReq{nullptr};  //!< int64 [count], contiguous.
    int64_t const* decodeVis{nullptr}; //!< int64 [count], contiguous.
    int32_t* blocks{nullptr};          //!< int32 [count, pageCapacity].
    int32_t* maskedBlocks{nullptr};    //!< Optional int32 [count, pageCapacity] with (1 << 30) on admitted-row holes.
    int32_t* ctx{nullptr};             //!< int32 [count].
    int32_t* vis{nullptr};             //!< int32 [count].
    uint8_t* valid{nullptr};           //!< bool/uint8 [count, pageCapacity].
    int32_t* reqCtx{nullptr};          //!< Optional int32 [count / nextN] when splitHeads is true.
    int32_t* schedule{nullptr};        //!< Optional int32 [numSms + 1, 2].
    int64_t tableStride{0};
    int64_t blocksStride{0};
    int64_t maskedStride{0};
    int64_t validStride{0};
    int32_t count{0};
    int32_t requestCount{0};
    int32_t sourcePages{0};
    int32_t contextRequests{0};
    int32_t pageCapacity{0};
    int32_t pps{0};
    int32_t nextN{1};
    int32_t numSms{0};
    int32_t splitKv{256};
    bool splitHeads{false};
    bool emitSchedule{false};
    bool vec4Ok{false};
    bool maskedVec4Ok{false};
    bool enablePdl{false};
};

struct ReindexSelectParams
{
    uint8_t const* q{nullptr};           //!< Packed MXFP4 [rows, 32, 64], contiguous, 16-B aligned.
    int32_t const* sfQ{nullptr};         //!< int32 [rows, 32], contiguous.
    uint32_t const* weights{nullptr};    //!< BF16 [rows, 32], contiguous.
    uint8_t const* pages{nullptr};       //!< uint8 [P, 64, 1, 68], 16-B aligned.
    int32_t const* table{nullptr};       //!< int32 [rows, cols], unit inner stride.
    int32_t const* rowRequests{nullptr}; //!< int32 [rows], contiguous.
    int32_t const* blocks{nullptr};      //!< int32 [rows, 2048], unit inner stride.
    int32_t const* counts{nullptr};      //!< int32 [rows], contiguous.
    int32_t const* positions{nullptr};   //!< int32 [rows, >= 16384], 16-B aligned.
    int32_t* out{nullptr};               //!< int32 [rows, 512], contiguous.
    int32_t rows{0};
    int32_t tableStride{0};
    int32_t blocksStride{0};
    int32_t posStride{0};
    int64_t pageStride{0};
    bool enablePdl{false};
};

struct StageCompactDedupParams
{
    int64_t const* swaSlots{nullptr};    //!< int64 [count, swaWidth], unit inner stride.
    int32_t const* mainLogical{nullptr}; //!< int32 [count, mainWidth], unit inner stride.
    void const* requests{nullptr};       //!< int64 or int32 [count], contiguous.
    int64_t const* visible{nullptr};     //!< int64 [count], contiguous.
    int32_t const* table{nullptr};       //!< int32 [tableRows, tableCols], unit inner stride.
    int32_t* reuseSwaTag{nullptr};       //!< int32 [count, capacity].
    int32_t* srcDesc{nullptr};           //!< int32 [count, capacity].
    int32_t* ownBlocks{nullptr};         //!< int32 [count].
    int32_t* lengths{nullptr};           //!< int32 [count].
    int32_t* indices{nullptr};           //!< int32 [count, capacity].
    int64_t swaRowStride{0};
    int64_t mainRowStride{0};
    int64_t rtagRowStride{0};
    int64_t descRowStride{0};
    int64_t idxRowStride{0};
    int64_t swaCapacity{0};
    int64_t mainCapacity{0};
    int32_t tableRows{0};
    int32_t tableCols{0};
    int64_t tableStride{0};
    int32_t pageShift{0};
    int32_t pageMask{0};
    int64_t maxPositions{0};
    int32_t bankExtra{0};
    int32_t count{0};
    int32_t swaWidth{0};
    int32_t mainWidth{0};
    int32_t capacity{0};
    bool requestsInt64{true};
    bool block8Aligned{false};
    bool enablePdl{false};
};

struct StageDequantParams
{
    uint8_t const* swaPool{nullptr};     //!< uint8 [swaCapacity, swaStride], 16-B aligned.
    uint8_t const* mainPool{nullptr};    //!< uint8 [mainCapacity, mainStride], 16-B aligned.
    int64_t const* swaSlots{nullptr};    //!< int64 [count, swaWidth] (used on reuse).
    int32_t const* srcDesc{nullptr};     //!< int32 [count, capacity] from StageCompactDedup.
    int32_t const* reuseSwaTag{nullptr}; //!< int32 [count, capacity] from StageCompactDedup.
    int32_t const* ownBlocks{nullptr};   //!< int32 [count] from StageCompactDedup.
    uint8_t* primary{nullptr};           //!< E4M3 [count, 128, 512], 32-B aligned.
    uint8_t* extra{nullptr};             //!< E4M3 [count, extraRows, 512], 32-B aligned.
    uint32_t* counter{nullptr};          //!< uint32 [1].
    float const* quantScale{nullptr};    //!< float32 [1] dynamic KV orig->quant scale.
    float* stagedScales{nullptr};        //!< float32 [2] ping-pong scale tracker.
    float const* qDequantScale{nullptr}; //!< float32 [1] Q quant->orig scale.
    float const* dequantScale{nullptr};  //!< float32 [1] KV quant->orig scale.
    float* bmm1Scale{nullptr};           //!< float32 [2].
    float* bmm2Scale{nullptr};           //!< float32 [1].
    uint8_t* qFixupTarget{nullptr};      //!< Optional E4M3 [qFixupChunks * 16], 16-B aligned.
    float const* qFixupScale{nullptr};   //!< Optional float32 [1].
    int64_t swaRowStride{0};
    int64_t descRowStride{0};
    int64_t rtagRowStride{0};
    int64_t swaPoolStride{0};
    int64_t mainPoolStride{0};
    int64_t swaCapacity{0};
    int32_t count{0};
    int32_t swaWidth{0};
    int32_t capacity{0};
    int32_t extraRows{0};
    int32_t slot{0};
    int32_t qFixupChunks{0};
    float softmaxScale{0.F};
    bool main32BAligned{false};
    bool reuse{false};
    bool earlyTrigger{false};
    bool pdlWait{false};
};

//! Whether the current device is SM103 and this build contains sm_103a images for these kernels.
bool isSupported();

//! Select top-512 positions per row from 16384 BF16 block-mapped logits on SM103.
void runSparseTopkBlocks(SparseTopkBlocksParams const& params, cudaStream_t stream);

//! Select top-512 mapped positions per row from up to 16384 BF16 scores on SM103.
void runMappedRadixTopk(MappedRadixTopkParams const& params, cudaStream_t stream);

//! Populate native index block tables, validity masks, and optional DeepGEMM schedule in one launch on SM103.
void runPreMqaMetadata(PreMqaMetadataParams const& params, cudaStream_t stream);

//! Compute fused sparse MXFP4 candidate logits and top-512 selection in one cluster launch on SM103.
void runReindexSelect(ReindexSelectParams const& params, cudaStream_t stream);

//! Compact and deduplicate selected SWA and main KV rows into staging descriptors on SM103.
void runStageCompactDedup(StageCompactDedupParams const& params, cudaStream_t stream);

//! Dequantize and stage compacted SWA/main rows to FP8 with dynamic scales and optional Q rescale on SM103.
void runStageDequant(StageDequantParams const& params, cudaStream_t stream);

} // namespace kernels::csa2Indexer

TRTLLM_NAMESPACE_END
