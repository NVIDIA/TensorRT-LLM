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
#include <cuda_runtime.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{

//! Philox subsequences from here up hold per-row streams: a row with its own seed/offset draws
//! from subsequence kPerRowSubsequenceBase | offset. A shared seed/offset makes the row index
//! the subsequence, which never reaches them. The speculative acceptance kernels follow the
//! same convention.
constexpr uint64_t kPerRowSubsequenceBase = 1ULL << 63;

//! \brief Inputs and outputs of the fused sampler.
//!
//! One fused invocation applies temperature, min-p, top-k and top-p together and decides
//! per row, on device, which of them to do any work for. The launcher selects a
//! single-CTA or multi-CTA execution family without changing this interface. A row that
//! enables no filter costs the softmax it would have paid anyway; the disable sentinels
//! below are what it is recognized by.
//!
//! The unifying observation: after the softmax's own max-reduce, w = exp(l/T - max) is
//! exactly p / p_max, and all three filters are thresholds on w --
//!   min-p keeps w >= minP                       (a constant, so it is free)
//!   top-k keeps the k largest                   (a threshold found by rank)
//!   top-p keeps the minimal mass-ordered prefix  (a threshold found by mass)
//! -- so the whole filter is a single comparison w >= t against the strictest of them.
struct FusedSamplingParams
{
    //! Input [numRows, vocabSize] of type T. Not modified.
    void const* logits{nullptr};
    //! Input [numRows]. Per-row temperature; rows at or below greedyTemperatureThreshold are greedy.
    float const* temperatures{nullptr};
    //! A row whose temperature is at or below this is greedy: its token is the argmax, the
    //! lowest index among equal maxima (torch.argmax's rule), and its distribution is the
    //! one-hot of that token, whatever the row's other parameters say. Exact ties therefore
    //! cannot be drawn from, which a small temperature alone would do. 0 (the default) makes
    //! only a non-positive temperature greedy.
    float greedyTemperatureThreshold{0.0f};
    //! Input [numRows], optional. Per-row k. Any value >= vocabSize (including the
    //! INT32_MAX disable sentinel) or <= 0 disables top-k for that row.
    int32_t const* topKs{nullptr};
    //! Input [numRows], optional. Per-row p. Any value >= 1 disables top-p for that row.
    float const* topPs{nullptr};
    //! Input [numRows], optional. Per-row min-p. Any value <= 0 disables it for that row.
    //! 1.0 keeps only the argmax, matching SamplingParams' explicit-greedy semantics.
    float const* minPs{nullptr};

    //! Input [1] or [numRows]. Philox seed/offset. Tensors rather than scalars so the
    //! call is legal inside a captured CUDA graph.
    uint64_t const* seed{nullptr};
    uint64_t const* offset{nullptr};
    //! Whether seed/offset carry one entry per row (a single-row call included) rather
    //! than one entry shared by several rows. A shared entry makes the row index the
    //! Philox subsequence, so rows still draw independent streams. A per-row offset
    //! instead names the row's own subsequence: its draws then depend only on its own
    //! seed/offset, not on its position in the batch, and rows need only distinct
    //! offsets, however many values each one draws.
    bool perRowRng{false};

    //! Output [numRows], optional. Sampled token ids.
    int32_t* outputTokens{nullptr};
    //! Output [numRows, vocabSize] float32, optional. The filtered, renormalized
    //! distribution -- what the rejection path needs and what a sort-free sampler
    //! cannot hand back.
    float* outputProbs{nullptr};
    //! Optional [numRows / slotRowsPerRequest] slots: row r writes its distribution (and scratch) in row
    //! r % slotRowsPerRequest of its request's slot, not the dense row, unless the slot is skipSlot or out of range.
    int64_t const* outputProbsSlots{nullptr};
    float* outputSlotProbs{nullptr};
    int64_t slotStride{0};
    int64_t slotRowStride{0};
    int32_t slotRowsPerRequest{1};
    int64_t numSlots{0};
    int64_t skipSlot{-1};

    int32_t numRows{0};
    int32_t vocabSize{0};
};

//! \brief Launch the fused sampler. Writes whichever of outputTokens / outputProbs is set.
template <typename T>
void invokeFusedSampling(FusedSamplingParams const& params, cudaStream_t stream);

} // namespace kernels

TRTLLM_NAMESPACE_END
