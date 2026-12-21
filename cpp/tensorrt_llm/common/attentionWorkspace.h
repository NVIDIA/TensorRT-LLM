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
#include "tensorrt_llm/common/workspace.h"

#include <cuda_fp8.h>
#include <vector_types.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

TRTLLM_NAMESPACE_BEGIN

namespace common::op
{

struct WorkspaceSlice
{
    size_t offset{};
    size_t size{};
};

// NOTE: Each Sizes/Layout/Views triplet (e.g. AttentionContextWorkspace{Sizes,Layout,Views})
// must be kept in sync: adding a field to Sizes requires a matching field in Layout and Views,
// and the buildXxxLayout() / materializeXxx() methods must process them in the same order.
// Tests in attentionWorkspaceTest.cpp verify consistency across these structs.
struct AttentionContextWorkspaceSizes
{
    size_t cublasWorkspace{CUBLAS_WORKSPACE_SIZE};
    size_t attentionMask{};
    size_t cuQSeqlens{};
    size_t cuKvSeqlens{};
    size_t cuMaskRows{};
    size_t rotaryInvFreq{};
    size_t qBuf{};
    size_t kBuf{};
    size_t vBuf{};
    size_t qkBuf{};
    size_t qkvBuf{};
    size_t qkFloatBuf{};
    size_t fp8QkvBuf{};
    size_t fp8QBuf{};
    size_t fp8KBuf{};
    size_t fp8VBuf{};
    size_t paddingOffset{};
    size_t encoderPaddingOffset{};
    size_t tokensInfo{};
    size_t fmhaTileCounter{};
    size_t fmhaBmm1Scale{};
    size_t fmhaBmm2Scale{};
    size_t sageQScale{};
    size_t sageKScale{};
    size_t sageVScale{};
    size_t sageKMean{};
    size_t sageKMeanSum{};
    size_t fmhaMultiCtasKvScratch{};
};

//! Scalar geometry and resolved backend choices for MHA context workspace sizing.
struct AttentionContextWorkspaceParams
{
    size_t elementSize{};
    size_t batchSize{};
    size_t querySequenceLength{};
    size_t kvSequenceLength{};
    size_t crossKvLength{}; //!< Encoder sequence extent; zero for self-attention.
    size_t packedTokenCount{};
    int numQueryHeads{};
    int numAttnKvHeads{};
    int headSize{};
    size_t totalKvTokenCount{}; //!< Packed K/V tokens, including cached context, for Sage staging and scales.
    int rotaryEmbeddingDim{};
    bool enableContextFmha{};
    bool fp8ContextFmha{};
    bool separateQAndKvInput{};
    bool sageAttention{};
    bool hopperSage{};
    bool sageSmoothK{};
    int sageQBlockSize{}; //!< Zero disables Q scales; positive values select the quantizer's scale geometry.
    int sageKBlockSize{};
    int sageVBlockSize{};
    bool sparseFmha{};
    int multiProcessorCount{}; //!< Device SM count used by sparse FMHA scratch sizing.
};

struct AttentionContextWorkspaceLayout
{
    WorkspaceSlice cublasWorkspace{};
    WorkspaceSlice attentionMask{};
    WorkspaceSlice cuQSeqlens{};
    WorkspaceSlice cuKvSeqlens{};
    WorkspaceSlice cuMaskRows{};
    WorkspaceSlice rotaryInvFreq{};
    WorkspaceSlice qBuf{};
    WorkspaceSlice kBuf{};
    WorkspaceSlice vBuf{};
    WorkspaceSlice qkBuf{};
    WorkspaceSlice qkvBuf{};
    WorkspaceSlice qkFloatBuf{};
    WorkspaceSlice fp8QkvBuf{};
    WorkspaceSlice fp8QBuf{};
    WorkspaceSlice fp8KBuf{};
    WorkspaceSlice fp8VBuf{};
    WorkspaceSlice paddingOffset{};
    WorkspaceSlice encoderPaddingOffset{};
    WorkspaceSlice tokensInfo{};
    WorkspaceSlice fmhaTileCounter{};
    WorkspaceSlice fmhaBmm1Scale{};
    WorkspaceSlice fmhaBmm2Scale{};
    WorkspaceSlice sageQScale{};
    WorkspaceSlice sageKScale{};
    WorkspaceSlice sageVScale{};
    WorkspaceSlice sageKMean{};
    WorkspaceSlice sageKMeanSum{};
    WorkspaceSlice fmhaMultiCtasKvScratch{};
    size_t totalSize{};
};

template <typename T>
struct AttentionContextWorkspaceViews
{
    void* cublasWorkspace{};
    T* attentionMask{};
    int* cuQSeqlens{};
    int* cuKvSeqlens{};
    int* cuMaskRows{};
    float* rotaryInvFreq{};
    T* qBuf{};
    T* kBuf{};
    T* vBuf{};
    T* qkBuf{};
    T* qkvBuf{};
    float* qkFloatBuf{};
    __nv_fp8_e4m3* fp8QkvBuf{};
    __nv_fp8_e4m3* fp8QBuf{};
    __nv_fp8_e4m3* fp8KBuf{};
    __nv_fp8_e4m3* fp8VBuf{};
    int* paddingOffset{};
    int* encoderPaddingOffset{};
    int2* tokensInfo{};
    uint32_t* fmhaTileCounter{};
    float* fmhaBmm1Scale{};
    float* fmhaBmm2Scale{};
    float* sageQScale{};
    float* sageKScale{};
    float* sageVScale{};
    float* sageKMean{};
    int64_t* sageKMeanSum{};
    void* fmhaMultiCtasKvScratch{};
};

struct AttentionGenerationWorkspaceSizes
{
    size_t partialOut{};
    size_t partialSum{};
    size_t partialMax{};
    size_t shiftKCache{};
    // Cascade-attention prefix-side partials (fp32), populated only when the
    // owning AttentionOp's generation path can dispatch the cascade fast-path.
    // See cascade::getCascadeWorkspaceSizes for the field layout.
    size_t cascadeOut{};
    size_t cascadeMax{};
    size_t cascadeSum{};
};

struct AttentionGenerationWorkspaceLayout
{
    WorkspaceSlice partialOut{};
    WorkspaceSlice partialSum{};
    WorkspaceSlice partialMax{};
    WorkspaceSlice shiftKCache{};
    WorkspaceSlice cascadeOut{};
    WorkspaceSlice cascadeMax{};
    WorkspaceSlice cascadeSum{};
    size_t totalSize{};
};

template <typename T>
struct AttentionGenerationWorkspaceViews
{
    T* partialOut{};
    float* partialSum{};
    float* partialMax{};
    T* shiftKCache{};
    float* cascadeOut{};
    float* cascadeMax{};
    float* cascadeSum{};
};

struct AttentionFlashMlaWorkspaceSizes
{
    size_t tileSchedulerMetadata{};
    size_t numSplits{};
    size_t softmaxLse{};
    size_t softmaxLseAccum{};
    size_t outAccum{};
};

struct AttentionFlashMlaWorkspaceLayout
{
    WorkspaceSlice tileSchedulerMetadata{};
    WorkspaceSlice numSplits{};
    WorkspaceSlice softmaxLse{};
    WorkspaceSlice softmaxLseAccum{};
    WorkspaceSlice outAccum{};
    size_t totalSize{};
};

struct AttentionXqaWorkspaceSizes
{
    size_t cuSeqlens{};
    size_t cuKvSeqlens{};
    size_t rotaryInvFreq{};
    size_t tokensInfo{};
    size_t bmm1Scale{};
    size_t bmm2Scale{};
    size_t sparseAttnCache{};
    size_t kernelWorkspace{};
};

struct AttentionXqaWorkspaceLayout
{
    WorkspaceSlice cuSeqlens{};
    WorkspaceSlice cuKvSeqlens{};
    WorkspaceSlice rotaryInvFreq{};
    WorkspaceSlice tokensInfo{};
    WorkspaceSlice bmm1Scale{};
    WorkspaceSlice bmm2Scale{};
    WorkspaceSlice sparseAttnCache{};
    WorkspaceSlice kernelWorkspace{};
    size_t totalSize{};
};

class AttentionWorkspaceManager
{
public:
    [[nodiscard]] static constexpr size_t multiCtasKvScratchBytes(size_t headDimV, int smCount) noexcept
    {
        // Each of the 256 rows per SM holds two FP32 statistics and headDimV FP16/BF16 partial output values.
        return size_t{256} * smCount * (2 * sizeof(float) + headDimV * sizeof(uint16_t));
    }

    [[nodiscard]] static constexpr int64_t multiCtasKvCounterBytes(
        int64_t numHeads, int64_t numSequences, int smCount) noexcept
    {
        auto const count = std::max<int64_t>(numHeads * numSequences, smCount);
        return ((count + 7) / 8 * 8) * sizeof(int32_t);
    }

    //! Size all MHA context buffers from geometry and resolved backend choices.
    //! Unfused Q/K/V and score buffers use padded counts because padding removal can make the packed token count
    //! smaller than batch size times the maximum context query length.
    [[nodiscard]] static AttentionContextWorkspaceSizes buildContextSizes(
        AttentionContextWorkspaceParams const& params) noexcept;

    static AttentionContextWorkspaceLayout buildContextLayout(
        AttentionContextWorkspaceSizes const& sizes, uintptr_t alignment = common::kCudaMemAlign)
    {
        AttentionContextWorkspaceLayout layout{};
        size_t offset = 0;
        layout.cublasWorkspace = nextSlice(offset, sizes.cublasWorkspace, alignment);
        layout.attentionMask = nextSlice(offset, sizes.attentionMask, alignment);
        layout.cuQSeqlens = nextSlice(offset, sizes.cuQSeqlens, alignment);
        layout.cuKvSeqlens = nextSlice(offset, sizes.cuKvSeqlens, alignment);
        layout.cuMaskRows = nextSlice(offset, sizes.cuMaskRows, alignment);
        layout.rotaryInvFreq = nextSlice(offset, sizes.rotaryInvFreq, alignment);
        layout.qBuf = nextSlice(offset, sizes.qBuf, alignment);
        layout.kBuf = nextSlice(offset, sizes.kBuf, alignment);
        layout.vBuf = nextSlice(offset, sizes.vBuf, alignment);
        layout.qkBuf = nextSlice(offset, sizes.qkBuf, alignment);
        layout.qkvBuf = nextSlice(offset, sizes.qkvBuf, alignment);
        layout.qkFloatBuf = nextSlice(offset, sizes.qkFloatBuf, alignment);
        layout.fp8QkvBuf = nextSlice(offset, sizes.fp8QkvBuf, alignment);
        layout.fp8QBuf = nextSlice(offset, sizes.fp8QBuf, alignment);
        layout.fp8KBuf = nextSlice(offset, sizes.fp8KBuf, alignment);
        layout.fp8VBuf = nextSlice(offset, sizes.fp8VBuf, alignment);
        layout.paddingOffset = nextSlice(offset, sizes.paddingOffset, alignment);
        layout.encoderPaddingOffset = nextSlice(offset, sizes.encoderPaddingOffset, alignment);
        layout.tokensInfo = nextSlice(offset, sizes.tokensInfo, alignment);
        layout.fmhaTileCounter = nextSlice(offset, sizes.fmhaTileCounter, alignment);
        layout.fmhaBmm1Scale = nextSlice(offset, sizes.fmhaBmm1Scale, alignment);
        layout.fmhaBmm2Scale = nextSlice(offset, sizes.fmhaBmm2Scale, alignment);
        layout.sageQScale = nextSlice(offset, sizes.sageQScale, alignment);
        layout.sageKScale = nextSlice(offset, sizes.sageKScale, alignment);
        layout.sageVScale = nextSlice(offset, sizes.sageVScale, alignment);
        layout.sageKMean = nextSlice(offset, sizes.sageKMean, alignment);
        layout.sageKMeanSum = nextSlice(offset, sizes.sageKMeanSum, alignment);
        layout.fmhaMultiCtasKvScratch = nextSlice(offset, sizes.fmhaMultiCtasKvScratch, alignment);
        layout.totalSize = offset;
        return layout;
    }

    template <typename T>
    static AttentionContextWorkspaceViews<T> materializeContext(
        void* workspace, AttentionContextWorkspaceLayout const& layout)
    {
        AttentionContextWorkspaceViews<T> views{};
        views.cublasWorkspace = ptr<void>(workspace, layout.cublasWorkspace);
        views.attentionMask = ptr<T>(workspace, layout.attentionMask);
        views.cuQSeqlens = ptr<int>(workspace, layout.cuQSeqlens);
        views.cuKvSeqlens = ptr<int>(workspace, layout.cuKvSeqlens);
        views.cuMaskRows = ptr<int>(workspace, layout.cuMaskRows);
        views.rotaryInvFreq = ptr<float>(workspace, layout.rotaryInvFreq);
        views.qBuf = ptr<T>(workspace, layout.qBuf);
        views.kBuf = ptr<T>(workspace, layout.kBuf);
        views.vBuf = ptr<T>(workspace, layout.vBuf);
        views.qkBuf = ptr<T>(workspace, layout.qkBuf);
        views.qkvBuf = ptr<T>(workspace, layout.qkvBuf);
        views.qkFloatBuf = ptr<float>(workspace, layout.qkFloatBuf);
        views.fp8QkvBuf = ptr<__nv_fp8_e4m3>(workspace, layout.fp8QkvBuf);
        views.fp8QBuf = ptr<__nv_fp8_e4m3>(workspace, layout.fp8QBuf);
        views.fp8KBuf = ptr<__nv_fp8_e4m3>(workspace, layout.fp8KBuf);
        views.fp8VBuf = ptr<__nv_fp8_e4m3>(workspace, layout.fp8VBuf);
        views.paddingOffset = ptr<int>(workspace, layout.paddingOffset);
        views.encoderPaddingOffset = ptr<int>(workspace, layout.encoderPaddingOffset);
        views.tokensInfo = ptr<int2>(workspace, layout.tokensInfo);
        views.fmhaTileCounter = ptr<uint32_t>(workspace, layout.fmhaTileCounter);
        views.fmhaBmm1Scale = ptr<float>(workspace, layout.fmhaBmm1Scale);
        views.fmhaBmm2Scale = ptr<float>(workspace, layout.fmhaBmm2Scale);
        views.sageQScale = ptr<float>(workspace, layout.sageQScale);
        views.sageKScale = ptr<float>(workspace, layout.sageKScale);
        views.sageVScale = ptr<float>(workspace, layout.sageVScale);
        views.sageKMean = ptr<float>(workspace, layout.sageKMean);
        views.sageKMeanSum = ptr<int64_t>(workspace, layout.sageKMeanSum);
        views.fmhaMultiCtasKvScratch = ptr<void>(workspace, layout.fmhaMultiCtasKvScratch);
        return views;
    }

    static AttentionGenerationWorkspaceLayout buildGenerationLayout(
        AttentionGenerationWorkspaceSizes const& sizes, uintptr_t alignment = common::kCudaMemAlign)
    {
        AttentionGenerationWorkspaceLayout layout{};
        size_t offset = 0;
        layout.partialOut = nextSlice(offset, sizes.partialOut, alignment);
        layout.partialSum = nextSlice(offset, sizes.partialSum, alignment);
        layout.partialMax = nextSlice(offset, sizes.partialMax, alignment);
        layout.shiftKCache = nextSlice(offset, sizes.shiftKCache, alignment);
        layout.cascadeOut = nextSlice(offset, sizes.cascadeOut, alignment);
        layout.cascadeMax = nextSlice(offset, sizes.cascadeMax, alignment);
        layout.cascadeSum = nextSlice(offset, sizes.cascadeSum, alignment);
        layout.totalSize = offset;
        return layout;
    }

    template <typename T>
    static AttentionGenerationWorkspaceViews<T> materializeGeneration(
        void* workspace, AttentionGenerationWorkspaceLayout const& layout)
    {
        AttentionGenerationWorkspaceViews<T> views{};
        views.partialOut = ptr<T>(workspace, layout.partialOut);
        views.partialSum = ptr<float>(workspace, layout.partialSum);
        views.partialMax = ptr<float>(workspace, layout.partialMax);
        views.shiftKCache = ptr<T>(workspace, layout.shiftKCache);
        views.cascadeOut = ptr<float>(workspace, layout.cascadeOut);
        views.cascadeMax = ptr<float>(workspace, layout.cascadeMax);
        views.cascadeSum = ptr<float>(workspace, layout.cascadeSum);
        return views;
    }

    static AttentionFlashMlaWorkspaceLayout buildFlashMlaLayout(
        AttentionFlashMlaWorkspaceSizes const& sizes, uintptr_t alignment = common::kCudaMemAlign)
    {
        AttentionFlashMlaWorkspaceLayout layout{};
        size_t offset = 0;
        layout.tileSchedulerMetadata = nextSlice(offset, sizes.tileSchedulerMetadata, alignment);
        layout.numSplits = nextSlice(offset, sizes.numSplits, alignment);
        layout.softmaxLse = nextSlice(offset, sizes.softmaxLse, alignment);
        layout.softmaxLseAccum = nextSlice(offset, sizes.softmaxLseAccum, alignment);
        layout.outAccum = nextSlice(offset, sizes.outAccum, alignment);
        layout.totalSize = offset;
        return layout;
    }

    static AttentionXqaWorkspaceLayout buildXqaLayout(
        AttentionXqaWorkspaceSizes const& sizes, uintptr_t alignment = common::kCudaMemAlign)
    {
        AttentionXqaWorkspaceLayout layout{};
        size_t offset = 0;
        layout.cuSeqlens = nextSlice(offset, sizes.cuSeqlens, alignment);
        layout.cuKvSeqlens = nextSlice(offset, sizes.cuKvSeqlens, alignment);
        layout.rotaryInvFreq = nextSlice(offset, sizes.rotaryInvFreq, alignment);
        layout.tokensInfo = nextSlice(offset, sizes.tokensInfo, alignment);
        layout.bmm1Scale = nextSlice(offset, sizes.bmm1Scale, alignment);
        layout.bmm2Scale = nextSlice(offset, sizes.bmm2Scale, alignment);
        layout.sparseAttnCache = nextSlice(offset, sizes.sparseAttnCache, alignment);
        layout.kernelWorkspace = nextSlice(offset, sizes.kernelWorkspace, alignment);
        layout.totalSize = offset;
        return layout;
    }

    template <typename T>
    static T* ptr(void* workspace, WorkspaceSlice const& slice)
    {
        if (workspace == nullptr || slice.size == 0)
        {
            return nullptr;
        }
        return reinterpret_cast<T*>(reinterpret_cast<int8_t*>(workspace) + slice.offset);
    }

private:
    static WorkspaceSlice nextSlice(size_t& offset, size_t size, uintptr_t alignment)
    {
        auto const slice = WorkspaceSlice{offset, size};
        offset += common::alignSize(size, alignment);
        return slice;
    }
};

} // namespace common::op

TRTLLM_NAMESPACE_END
