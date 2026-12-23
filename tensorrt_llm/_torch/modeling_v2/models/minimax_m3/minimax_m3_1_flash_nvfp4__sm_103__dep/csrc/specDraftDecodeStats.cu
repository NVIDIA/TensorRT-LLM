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

// The generation branch of FlashInfer's trtllm_paged_attention_launcher (data/csrc/trtllm_fmha_kernel_launcher.cu of
// the pinned flashinfer-python) for the operands trtllm_paged_attention_decode passes it, built on FlashInfer's own
// trtllm-gen FMHA runner headers and kernel meta info. Every runner parameter is set as there; the one difference is
// the LSE request: the stats buffer is carved from the workspace exactly as for an LSE, but no LSE pointer is set, so
// the runner launches the attention (and its reduction kernel, where the kernel has one) and not the LSE kernel.

// TRT-LLM defines EXCLUDE_SM_100 in every build whose CUDA architectures leave out sm_100 (an sm_103-only build, for
// one). FlashInfer reads the same macro as "no sm_100-family trtllm-gen kernels" and compiles its kernel registry out:
// getTllmFmhaKernels returns nullptr and the runner's first call dereferences it. This unit runs FlashInfer's sm_100
// family cubins on the sm_100 family this target is built for, so it always keeps the registry.
#undef EXCLUDE_SM_100

#include <flashinfer/allocator.h>
#include <flashinfer/trtllm/fmha/fmhaRunner.cuh>
#include <flashinfer/trtllm/fmha/fmhaRunnerParams.h>

#include "minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep/csrc/specDraftDecodeStats.h"

#include <algorithm>
#include <exception>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31Sm103Dep
{
namespace
{

// FlashInfer's kTrtllmGenSoftmaxStatsGuardBytes: the slack it carves after the stats.
constexpr size_t kSoftmaxStatsGuardBytes = 1 * 1024 * 1024;

Data_type toDataType(DraftDecodeStatsDtype dtype)
{
    return dtype == DraftDecodeStatsDtype::kE4m3 ? Data_type::DATA_TYPE_E4M3 : Data_type::DATA_TYPE_BF16;
}

// One runner per (Q, KV, O) types, as FlashInfer's TllmGenFmhaRunnerCache keeps them.
std::shared_ptr<TllmGenFmhaRunner> runnerFor(Data_type q, Data_type kv, Data_type o)
{
    using Key = std::tuple<int, int, int>;

    struct KeyHash
    {
        size_t operator()(Key const& k) const
        {
            return std::hash<int>()(std::get<0>(k)) ^ (std::hash<int>()(std::get<1>(k)) << 1)
                ^ (std::hash<int>()(std::get<2>(k)) << 2);
        }
    };

    static std::unordered_map<Key, std::shared_ptr<TllmGenFmhaRunner>, KeyHash> cache;
    static std::mutex mutex;
    Key const key{static_cast<int>(q), static_cast<int>(kv), static_cast<int>(o)};
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it == cache.end())
    {
        it = cache.emplace(key, std::make_shared<TllmGenFmhaRunner>(q, kv, kv, o)).first;
    }
    return it->second;
}

// FlashInfer's fixedWindowBinds for the causal generation mask.
bool causalWindowBinds(int64_t maxKvLen, int64_t windowLeft)
{
    return windowLeft >= 0 && maxKvLen > windowLeft + 1;
}

size_t multiCtasKvCounterBytes(int64_t batch, int64_t numQoHeads, int64_t smCount)
{
    size_t const slots
        = std::max(static_cast<size_t>(batch) * static_cast<size_t>(numQoHeads), static_cast<size_t>(smCount));
    return (slots + 7) / 8 * 8 * sizeof(uint32_t);
}

void runDecode(DraftDecodeStatsParams const& p, cudaStream_t stream)
{
    Data_type const qType = toDataType(p.qDtype);
    Data_type const kvType = toDataType(p.kvDtype);
    Data_type const oType = toDataType(p.oDtype);
    FLASHINFER_CHECK(p.numQoHeads % p.numKvHeads == 0, "num_qo_heads must be a multiple of num_kv_heads");
    auto const transformMode = static_cast<Bf16QFp8KvTransformMode>(p.bf16qFp8kvTransformMode);
    if (transformMode != Bf16QFp8KvTransformMode::Full)
    {
        FLASHINFER_CHECK(qType == Data_type::DATA_TYPE_BF16 && kvType == Data_type::DATA_TYPE_E4M3
                && oType == Data_type::DATA_TYPE_BF16,
            "the BF16-query FP8-KV transform needs BF16 query and output and E4M3 K / V");
    }
    // trtllm_paged_attention_decode: causal, right window 0 with a left window, else none.
    int64_t const windowRight = p.windowLeft >= 0 ? 0 : -1;

    auto runner = runnerFor(qType, kvType, oType);
    TllmGenFmhaRunnerParams rp{};
    rp.mBf16QFp8KvTransformMode = transformMode;
    rp.qPtr = p.query;
    rp.kPtr = p.keyCache;
    rp.vPtr = p.valueCache;
    rp.slidingWindowKvPoolPtr = nullptr;
    rp.kvPageIdxPtr = p.blockTables;
    rp.kSfBasePtr = nullptr;
    rp.vSfBasePtr = nullptr;
    rp.seqLensKvPtr = p.seqLens;
    rp.oPtr = p.out;
    rp.mHeadDimQk = p.headDim;
    rp.mHeadDimV = p.headDim;
    rp.mNumHeadsQ = p.numQoHeads;
    rp.mNumHeadsKv = p.numKvHeads;
    rp.mNumHeadsQPerKv = p.numQoHeads / p.numKvHeads;
    rp.mBatchSize = p.batch;
    rp.mMaxSeqLenKv = p.maxKvLen;
    rp.mMaxNumPagesPerSeqKv = p.maxNumBlocksPerSeq;
    rp.mNumTokensPerPage = p.pageSize;
    rp.mQkvLayout = QkvLayout::PagedKv;
    rp.mMultiProcessorCount = p.smCount;
    rp.qStrideTokens = p.qStrideTokens;
    rp.qStrideHeads = p.qStrideHeads;
    rp.kStrideKeysValues = p.kvStrideKeysValues;
    rp.kStrideHeads = p.kvStrideHeads;
    rp.kStrideBatch = p.kvStrideBatch;
    rp.vStrideKeysValues = p.kvStrideKeysValues;
    rp.vStrideHeads = p.kvStrideHeads;
    rp.vStrideBatch = p.kvStrideBatch;
    rp.kSfStrideHeads = 0;
    rp.kSfStrideBatch = 0;
    rp.vSfStrideHeads = 0;
    rp.vSfStrideBatch = 0;
    rp.mNumPagesInMemPool = p.numPagesInMemPool;
    rp.stream = stream;
    rp.outputScale = p.bmm2Scale;
    rp.outputScalePtr = nullptr;
    rp.mScaleSfKv = 1.0f;
    rp.kvSfScalePtr = nullptr;
    rp.scaleSoftmaxLog2 = p.bmm1Scale * M_LOG2E;
    rp.scaleSoftmaxLog2Ptr = nullptr;
    rp.oSfPtr = nullptr;
    rp.dsv4InvRopeCosSinCachePtr = nullptr;
    rp.dsv4OScalePtr = nullptr;
    rp.mDsv4ScaleBufM = 0;
    rp.mFusesDsv4InvRopeFp8Quant = false;
    rp.mSfStartTokenIdx = 0;
    rp.mScaleSfO = -1.0;
    rp.mChunkedAttentionSize = 0;
    rp.mLeftSlidingWindow = p.windowLeft;
    rp.mRightSlidingWindow = windowRight;
    rp.variableWindowTokenStartsPtr = nullptr;
    rp.variableWindowTokenEndsPtr = nullptr;
    rp.mMaxSeqLenQ = p.maxQLen;
    rp.mSumOfSeqLensQ = p.sumSeqQ;
    rp.mUsesSharedPagedKvIdx = true;
    rp.ptrAttentionSinks = nullptr;
    rp.enable_pdl = p.enablePdl;
    rp.mUseBlockSparseAttention = false;
    rp.mSparseMlaType = TrtllmGenSparseMlaType::None;
    rp.mSparseMlaTopK = 0;
    rp.sparseMlaTopKLensPtr = nullptr;
    rp.mHasSlidingWindowKvPool = false;

    flashinfer::AlignedAllocator allocator(p.workspace, p.workspaceBytes);
    rp.mMaskType = causalWindowBinds(p.maxKvLen, p.windowLeft) ? TrtllmGenAttentionMaskType::SlidingOrChunkedCausal
                                                               : TrtllmGenAttentionMaskType::Causal;
    rp.mKernelType = FmhaKernelType::Generation;
    rp.mTileScheduler = TileScheduler::Static;
    rp.mMultiCtasKvMode = true;
    rp.cumSeqLensQPtr = nullptr;
    rp.cumSeqLensKvPtr = nullptr;
    FLASHINFER_CHECK(p.counters != nullptr && reinterpret_cast<std::uintptr_t>(p.counters) % 16 == 0,
        "the multi-CTA KV counter buffer must be 16-byte aligned");
    FLASHINFER_CHECK(static_cast<size_t>(p.counterBytes) >= multiCtasKvCounterBytes(p.batch, p.numQoHeads, p.smCount),
        "the multi-CTA KV counter buffer is too small");
    rp.multiCtasKvCounterPtr = reinterpret_cast<int32_t*>(p.counters);

    // The LSE request's stats carve-out, without the LSE: lsePtr stays null.
    size_t const softmaxSlots = static_cast<size_t>(p.numQoHeads) * static_cast<size_t>(p.batch)
        * static_cast<size_t>((p.maxQLen + 255) / 256 * 256);
    rp.softmaxStatsPtr = allocator.aligned_alloc<float2>(
        sizeof(float2) * softmaxSlots + kSoftmaxStatsGuardBytes, 16, "trtllm_gen_softmax_workspace");
    FLASHINFER_CHECK(static_cast<void*>(rp.softmaxStatsPtr) == p.workspace, "the workspace must be 16-byte aligned");
    rp.lsePtr = nullptr;
    rp.multiCtasKvScratchPtr = allocator.aligned_alloc<void>(0, 16, "trtllm_gen_scratch_workspace");
    rp.mMultiCtasKvScratchBytes = allocator.remaining_space;

    rp.mSkipsSoftmaxWhenPossible = false;
    rp.mSkipSoftmaxThresholdScaleFactor = 0.0f;
    rp.mUseFp16Softmax = false;
    rp.mUsesSpcompress = false;

    auto const [found, info] = runner->isSupportedWithInfo(rp);
    FLASHINFER_CHECK(found, "Missing TRTLLM-GEN kernel (decode): " + info);
    runner->run(rp);
}

} // namespace

cudaError_t invokeDraftDecodeStats(DraftDecodeStatsParams const& params, cudaStream_t stream, std::string* error)
{
    try
    {
        runDecode(params, stream);
    }
    catch (std::exception const& e)
    {
        if (error != nullptr)
        {
            *error = e.what();
        }
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

} // namespace minimaxM31Sm103Dep
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
