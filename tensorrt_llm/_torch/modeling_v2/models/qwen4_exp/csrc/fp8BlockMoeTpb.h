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

#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels::fp8_block_moe_tpb
{

//! Decode routed experts over 128-row intermediate blocks (e4m3, fp32 128x128 weight and 1x128 activation scales).
//! Block j of a rank is one (expert, intermediate block) pair, block-major (H = hidden, H / 128 k-blocks):
//!   w1 [blocks, 256, H] e4m3 [128 up rows ; 128 gate rows], s1 [blocks, 2, H / 128] fp32 their block scales;
//!   w2 [blocks, H, 128] e4m3 the block's down_proj columns, s2 [blocks, H / 128] fp32 their block scales.
//! Expert e's block b lives on attention-TP rank (e + b) % 4: rank r stores block b < 4 of e at j = e and, when an
//! expert has a fifth block, block 4 (when e % 4 == r) at j = experts + e / 4, so each rank holds at least one
//! block of every expert.
constexpr int kMaxRows = 8;
constexpr int kTpbRanks = 4;
constexpr int kLamportSlots = 3;
constexpr int kShItemCols = 32; //!< intermediate columns of one shared item

//! The checkpoint sizes a launch compiles for (TpbParams::hidden / experts / topK pick one).
struct TpbGeometry
{
    int hidden;
    int experts;
    int topK;
    int expertBlocks; //!< 128-row intermediate blocks of an expert (4 or 5)
    int shItems;      //!< work items of the folded shared-expert slice: its TP4 share over kShItemCols

    //! Blocks a rank holds (experts * expertBlocks / 4).
    constexpr int blocks() const
    {
        return experts * expertBlocks / kTpbRanks;
    }
};

//! Qwen3.8-Flash-Next: hidden 2560, 512 experts, top 10, intermediate 640, shared intermediate 640.
constexpr TpbGeometry kQwen38Flash{2560, 512, 10, 5, 5};
//! Qwen4-35B-A3B: hidden 2048, 256 experts, top 8, intermediate 512, shared intermediate 512.
constexpr TpbGeometry kQwen4A3b{2048, 256, 8, 4, 4};

//! The compiled geometry of (hidden, experts, topK), or nullptr.
TpbGeometry const* tpbGeometry(int hidden, int experts, int topK);

//! Arguments of one TPB launch (layouts above; T = numRows).
struct TpbParams
{
    int hidden;         //!< H: the geometry's (TpbGeometry)
    int experts;        //!< E
    int topK;           //!< K
    void const* logits; //!< [T, E] bf16
    uint8_t const* xq;  //!< [T, H] e4m3
    float const* xsf;   //!< [H / 128, xsfStride] fp32: the 1x128 scales of xq, transposed
    int xsfStride;      //!< row stride of xsf, in elements
    uint8_t const* w1;  //!< [blocks, 256, H] e4m3
    float const* s1;    //!< [blocks, 2, H / 128] fp32
    uint8_t const* w2;  //!< [blocks, H, 128] e4m3
    float const* s2;    //!< [blocks, H / 128] fp32
    int rank;           //!< this rank of kTpbRanks
    int numRows;        //!< 1..8
    //! Optional fold of this rank's TP slice of the bf16 shared expert (shBlocks = shItems items of 32 columns;
    //! 3..8 rows): the partial also accumulates sigmoid(gate logit) * the slice's down projection in fp32 before the
    //! bf16 rounding.
    void const* shX;  //!< [T, H] bf16: the MoE site's rows
    void const* shGu; //!< [shItems, 64, H] bf16: item sb, 8 groups of 4 columns, each [gate rows (4) ; up rows (4)]
    void const* shGl; //!< [H] bf16: the gate-logit row
    void const* shDn; //!< [shItems, H, 32] bf16: down_proj's columns of item sb
    int shBlocks;     //!< shItems with the shared-expert fold, else 0
    void* out;        //!< [T, H] bf16: this rank's partial, or the 4-rank TP sum when lamportCounters != nullptr
    void* workspace;  //!< tpbWorkspaceBytes(), zeroed once; its grid counter only grows (one per device)
    //! Optional 4-rank Lamport IPC TP-sum epilogue (all 4 peers and lamportCounters non-null): each peer buffer is
    //! [kLamportSlots, kTpbRanks, kMaxRows, H] bf16 initialized to -0.0bf16 (0x80008000u), and lamportCounters is
    //! [kMaxRows * (H / 4)] int32_t initialized to 0 (one rotating slot index 0..2 per 4-bf16 unit).
    void* lamportPeers[kTpbRanks];
    int32_t* lamportCounters;
};

//! Bytes of the per-device workspace launchTpb takes.
size_t tpbWorkspaceBytes();

//! One launch of 8-CTA clusters (up to 2 rows) or 4-CTA clusters (3..8 rows).
void launchTpb(TpbParams const& params, bool pdl, cudaStream_t stream);

} // namespace kernels::fp8_block_moe_tpb

TRTLLM_MV2_NAMESPACE_END
