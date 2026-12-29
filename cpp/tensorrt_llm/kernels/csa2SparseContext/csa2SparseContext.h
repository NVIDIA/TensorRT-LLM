/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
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

namespace kernels::csa2SparseContext
{

//! FP8 sparse context attention of DeepSeek-V4.1 CSA2 over the shared KV bank (SM100 family).
//!
//! Every query token (64 heads x 512 channels) attends to the bank rows its index row lists: the first lens[t]
//! entries of indices[t], clamped to [1, maxKeys]; entries outside [0, bankRows) read row 0, which the bank keeps
//! zero. Q and the bank are E4M3. Logits are (Q K^T) * bmm1Scale[0] and the output is softmax(logits) V * bmm2Scale[0]
//! with the attention sink in the denominator; P is rounded to E4M3 (x448) for the PV product, as in the trtllm-gen
//! FP8 context kernel. The output is BF16 [numTokens, 64, 512], or the o_a projection's E4M3 input made of it
//! (OutputMode).
//!
//! Q may also be given in BF16 together with the staging quant scale: the kernel then quantizes it on load to exactly
//! the bytes the context FP8 quantizer (quantizeCopyInputToFp8Kernel) writes, e4m3(rn_satfinite(float(q) * qScale)),
//! so no separate quantization pass is needed.
//!
//! The kernel is persistent: one CTA per SM, each holding the whole tensor memory (512 columns) and most of the
//! shared memory. The SM100-family kernel launches without PDL; the SM103 exact-softmax engine supports PDL when
//! enablePdl is set. run() needs no workspace, allocates nothing and does not synchronize, so it can be captured in a
//! CUDA graph. Invalid bank row indices and out-of-range RoPE positions clamp to row 0.

constexpr int kNumHeads = 64;
constexpr int kHeadDim = 512;
constexpr int kMxfp8OutputGroups = 8;

//! Output format written by the CSA2 sparse MLA attention kernel.
enum class OutputMode
{
    kBf16,        //!< BF16 [numTokens, 64, 512].
    kFp8Block128, //!< Inverse-RoPE + per-128-channel E4M3 with FP32 scales (context O-A).
    kMxfp8,       //!< Inverse-RoPE + per-32-channel E4M3 with CUTLASS 128x4 UE8M0 scales (context or decode O-A).
};

struct Csa2SparseContextParams
{
    int numTokens{0};             //!< Query tokens.
    OutputMode outputMode{OutputMode::kBf16};
    bool zeroOnEmpty{false};      //!< Write zeros when lens[t] <= 0 (decode); else clamp to [1, maxKeys] (context).
    bool fullSwaWindow{false};    //!< Single SWA continuation with a full first window. Reuse still checks indices.
    bool enablePdl{false};        //!< Launch SM103 engine with programmatic dependent launch.
    int highBatchMinTokens{1536}; //!< Token threshold to switch SM103 decode half-ring from 10w to 12w.

    void const* q{nullptr};       //!< E4M3 or BF16 [numTokens, 64, 512], unit channel stride, 16-B aligned.
    bool qBf16{false};            //!< Q is BF16 and is quantized with qScale in the kernel.
    int64_t qTokenStride{0};      //!< In elements; a multiple of 16 bytes.
    int64_t qHeadStride{0};       //!< In elements; a multiple of 16 bytes.
    float const* qScale{nullptr}; //!< FP32 [1] quant scale of BF16 Q (device); unused for E4M3 Q.

    void const* bank{nullptr};    //!< E4M3 [bankRows, 512], contiguous rows, 16-B aligned; row 0 is zero.
    int64_t bankRows{0};

    int32_t const* indices{nullptr}; //!< int32 [numTokens, >= maxKeys] bank rows, unit column stride, 16-B aligned.
    int64_t indexStride{0};          //!< Row stride in elements; a multiple of 4.
    int maxKeys{0};                  //!< Index columns a query may use.
    int32_t const* lens{nullptr};    //!< int32 [numTokens] keys per query.

    float const* bmm1Scale{nullptr}; //!< FP32 [2] (device): {logit scale, logit scale * log2(e)}.
    float const* bmm2Scale{nullptr}; //!< FP32 [1] (device): output scale (|bmm2Scale| >= 2^-31 for -100 <= gap < 0).
    float const* attnSinks{nullptr}; //!< FP32 [64] in natural-log units, or nullptr for no sink.

    void* out{nullptr};              //!< BF16 [numTokens, 64, 512], unit channel stride, 16-B aligned.
    int64_t outTokenStride{0};       //!< In elements; a multiple of 8.
    int64_t outHeadStride{0};        //!< In elements; a multiple of 8.

    //! OutputMode::kFp8Block128: the o_a projection's E4M3 input (inverseRopeFp8Quant of out, quantized from the FP32
    //! output) with one FP32 scale max(amax, 1e-12) / 448 per head and 128-channel block. Head h is head
    //! h % headsPerGroup of group h / headsPerGroup.
    void* fp8Out{nullptr};     //!< E4M3 [groups, numTokens, headsPerGroup * 512], unit channel stride, 32-B aligned.
    int64_t fp8GroupStride{0}; //!< In bytes; a multiple of 32.
    int64_t fp8TokenStride{0}; //!< In bytes; a multiple of 32.
    //! FP32 [groups, headsPerGroup * 4, fp8ScaleRows] with unit token stride, or unit block stride (token-major
    //! storage, written a token at a time).
    float* fp8Scale{nullptr};
    int64_t fp8ScaleGroupStride{0};   //!< In elements.
    int64_t fp8ScaleBlockStride{0};   //!< In elements.
    int64_t fp8ScaleTokenStride{1};   //!< In elements.
    int fp8ScaleRows{0};              //!< numTokens rounded up to 4; the rows past numTokens are zeroed.
    int headsPerGroup{0};
    void const* positions{nullptr};   //!< int32 or int64 [numTokens] RoPE positions.
    bool positions64{false};
    float const* ropeCosSin{nullptr}; //!< FP32 [ropeCosSinRows, 64]: 32 cos then 32 sin per position, 16-B aligned.
    int64_t ropeCosSinRows{0};        //!< Number of rows in ropeCosSin; out-of-range positions clamp to row 0.

    //! OutputMode::kMxfp8: grouped O-A input. SM103 engine context tiles match mxfp8_quantize; decode and the
    //! SM100-family context kernel are bit-exact to projection.inverse_rope_mxfp8 of the BF16 output. Head h is head
    //! h % 8 of group h / 8; the last 64 channels of a head are rotated back in GPT-J pairs at the token's position
    //! (positions, ropeCosSin above) and rounded to BF16 before their 32-channel blocks are quantized.
    void* mxfp8Out{nullptr};   //!< E4M3 [8, numTokens, 4096], contiguous, 32-B aligned.
    void* mxfp8Scale{nullptr}; //!< UE8M0 [8 * pad128(numTokens) * 128], CUTLASS 128x4 swizzled, padding rows zeroed.
};

//! Whether this build carries the kernel for the current device (an SM100-family GPU with a matching image).
bool isSupported();

//! Sets the kernel's shared-memory attributes on the current device ahead of its first launch (a launch sets them
//! once otherwise). Returns whether the four-slot KV ring is available: on SM107 it needs the oversized shared-memory
//! mode, which the driver may refuse; launches then run three slots, which write the same bytes.
bool prepare();

//! Whether the SM103 exact-softmax Sparse MLA engine is available on the current device.
bool isSm103EngineSupported();

//! Launches the kernel on stream (nothing for numTokens == 0).
void run(Csa2SparseContextParams const& params, cudaStream_t stream);

} // namespace kernels::csa2SparseContext

TRTLLM_NAMESPACE_END
