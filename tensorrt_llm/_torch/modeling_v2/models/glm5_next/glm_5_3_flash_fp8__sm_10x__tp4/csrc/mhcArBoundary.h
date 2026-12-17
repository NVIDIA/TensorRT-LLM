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
// The tensor-parallel all-reduce of a decode step's partial rows fused with the mHC boundary after it
// (GLM-5.3-Flash at tp4).
#pragma once

#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

//! The most rows (tokens) one call takes.
constexpr int kMhcArBoundaryMaxRows = 128;
//! Below this many rows the mixer multiplies the new streams before their BF16 rounding; from it on, the rounded
//! streams.
constexpr int kMhcArBoundaryRoundedRows = 32;
//! The hidden size the kernel is compiled for.
constexpr int kMhcArBoundaryHidden = 4096;
//! The number of residual streams (hc_mult) the kernel is compiled for.
constexpr int kMhcArBoundaryMult = 4;
//! The size of the tensor-parallel group the kernel is compiled for.
constexpr int kMhcArBoundaryRanks = 4;
//! The mixer's outputs: pre and post (one per stream) and comb (one per pair of streams).
constexpr int kMhcArBoundaryMix = (2 + kMhcArBoundaryMult) * kMhcArBoundaryMult;
//! The FP32 slots of a partial given before its last sum (MhcArBoundaryArgs::partialSlots).
constexpr int kMhcArBoundarySlots = 9;
//! The pointers in the all-reduce workspace's table: three buffer sets per rank, the flag and the layout buffers.
constexpr int kMhcArBoundaryWorkspacePointers = 3 * kMhcArBoundaryRanks + 2;

//! The operands of one mhcArBoundary() call. Every tensor is contiguous; partial, residual, post, comb, fn and the
//! outputs written in 16-byte stores (residualOut, layerInput) start on 16-byte boundaries. Every output is a
//! separate tensor: none of them may alias an input.
struct MhcArBoundaryArgs
{
    void** workspace;    //!< the TP group's TensorRT-LLM all-reduce workspace (Lamport buffers, flag, sizes)
    int rank;            //!< this rank in the group of 4
    void const* partial; //!< [M, 4096] bf16 this rank's partial output of the block (unless partialSlots)
    //! or null; else the partial is given before its last sum, as [M, 9, 4096] fp32 slots, and is
    //! bf16(slot 8 + slot 0 + slot 1 + ... + slot 7), added in that order (the decode MoE engine's experts: the shared
    //! one, then the picks); `partial` is then not read
    float const* partialSlots;
    void const* residual;   //!< [M, 4, 4096] bf16 the streams before the block's post-mapping
    float const* postPrev;  //!< [M, 4]
    float const* combPrev;  //!< [M, 4, 4] Sinkhorn-normalized, or with combLogitsIn its input (the logits)
    float const* fn;        //!< [24, 4 * 4096] the next block's mixer weights
    float const* scale;     //!< [3]
    float const* base;      //!< [24]
    void const* normWeight; //!< [4096] bf16 the next block's input RMSNorm
    void* residualOut;      //!< [M, 4, 4096] bf16
    float* postOut;         //!< [M, 4]
    float* combOut;         //!< [M, 4, 4] Sinkhorn-normalized, or with combLogitsOut its input (the logits)
    void* layerInput;       //!< [M, 4096] bf16 RMS-normalized
    int rows;               //!< M, 1 to kMhcArBoundaryMaxRows
    int sinkhornIters;      //!< at least 1
    float normEps;          //!< the mixer's RMS epsilon
    float hcEps;            //!< added to pre
    float sinkhornEps;      //!< the Sinkhorn normalization's epsilon
    float postMult;         //!< post's multiplier
    float layerInputEps;    //!< the next block's RMSNorm epsilon
    bool combLogitsIn;      //!< combPrev holds the previous boundary's Sinkhorn input, normalized here first
    bool combLogitsOut;     //!< combOut gets the Sinkhorn input, which the next boundary normalizes
    bool pdl;               //!< programmatic dependent launch (only the weights are read before the wait)
};

//! One launch on `stream`: the all-reduce reads and rotates the workspace's Lamport state, so it is ordered with the
//! other users of that workspace (the library's one-shot all-reduce) by the stream. The grid is one cluster of 16 CTAs
//! per group of rows, every cluster resident at once on an idle device: groups of 8 rows below
//! kMhcArBoundaryRoundedRows, else the smallest group of 8, 12, 16 or 20 rows whose clusters the device holds (on
//! GB300, 7 clusters: 8 rows up to 56 rows, 12 up to 84, 16 up to 112, then 20).
//!
//! Returns cudaErrorInvalidValue for a row count out of range, cudaErrorCooperativeLaunchTooLarge when the device
//! cannot hold every cluster of the grid at once, and otherwise the result of the CUDA calls.
cudaError_t mhcArBoundary(MhcArBoundaryArgs const& args, cudaStream_t stream);

//! The most rows R such that mhcArBoundary() runs every row count from 1 to R on `device` (the current device), at
//! most kMhcArBoundaryMaxRows; 0 if it runs none.
cudaError_t mhcArBoundaryMaxRows(int device, int& maxRows);

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
