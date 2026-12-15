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

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/csa2Indexer/csa2Indexer.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <algorithm>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <limits>
#include <optional>
#include <torch/library.h>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace csa2 = kernels::csa2Indexer;

bool isAlignedPtr(void const* ptr, size_t alignment)
{
    return (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) == 0;
}

bool csa2IndexerSm103Supported()
{
    return csa2::isSupported();
}

void csa2BlockSelectSm103(at::Tensor const& logits, at::Tensor const& maxima, at::Tensor const& valid,
    at::Tensor const& visible, at::Tensor& output, std::optional<at::Tensor> const& published,
    std::optional<at::Tensor> const& sparseIds, std::optional<at::Tensor> const& sparseCounts, bool enablePdl)
{
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.scalar_type() == at::kFloat,
        "CSA2 BlockSelect expects CUDA FP32 logits");
    auto const device = logits.device();
    int64_t const rows = logits.size(0);
    int64_t const width = logits.size(1);
    auto matrix = [&](at::Tensor const& t, at::ScalarType type, int64_t columns)
    {
        return t.device() == device && t.scalar_type() == type && t.dim() == 2 && t.size(0) == rows
            && t.size(1) >= columns && t.stride(1) == 1;
    };
    auto writableMatrix = [&](at::Tensor const& t, int64_t columns)
    { return matrix(t, at::kInt, columns) && (rows <= 1 || t.stride(0) >= columns); };
    auto rowScalar = [&](at::Tensor const& t)
    { return t.device() == device && t.scalar_type() == at::kInt && t.numel() == rows && t.is_contiguous(); };
    TORCH_CHECK(rows > 0 && rows <= INT32_MAX && width > 0 && width <= csa2::kBlockSelectMaxWidth
            && logits.stride(1) == 1 && logits.stride(0) % 4 == 0 && isAlignedPtr(logits.data_ptr(), 16)
            && matrix(maxima, at::kFloat, ((width + 127) / 128) * 4) && maxima.stride(0) % 4 == 0
            && isAlignedPtr(maxima.data_ptr(), 16) && matrix(valid, at::kBool, (width + 63) / 64) && rowScalar(visible)
            && writableMatrix(output, csa2::kBlockSelectTopK) && output.size(1) == csa2::kBlockSelectTopK,
        "CSA2 BlockSelect has unsupported input or output geometry");

    TORCH_CHECK(published.has_value() == sparseIds.has_value() && published.has_value() == sparseCounts.has_value(),
        "CSA2 BlockSelect requires all publication tensors together");
    int64_t pubWidth = 0;
    if (published)
    {
        TORCH_CHECK(published->dim() == 2, "CSA2 BlockSelect has unsupported publication geometry");
        pubWidth = published->size(1);
        TORCH_CHECK(pubWidth % 32 == 0 && pubWidth <= INT32_MAX - 32
                && pubWidth >= 8 * std::min<int64_t>(csa2::kBlockSelectPublishK, (width + 7) / 8)
                && writableMatrix(*published, pubWidth) && published->stride(0) % 4 == 0
                && isAlignedPtr(published->data_ptr(), 16) && writableMatrix(*sparseIds, pubWidth / 8)
                && rowScalar(*sparseCounts),
            "CSA2 BlockSelect has unsupported publication geometry");
    }

    c10::cuda::CUDAGuard const guard(device);
    TORCH_CHECK(csa2::isSupported(), "CSA2 BlockSelect requires SM103 and an sm_103a build");
    csa2::BlockSelectParams params{};
    params.logits = logits.data_ptr<float>();
    params.maxima = maxima.data_ptr<float>();
    params.valid = static_cast<uint8_t const*>(valid.data_ptr());
    params.visible = visible.data_ptr<int32_t>();
    params.output = output.data_ptr<int32_t>();
    params.logitsStride = logits.stride(0);
    params.maximaStride = maxima.stride(0);
    params.validStride = valid.stride(0);
    params.outputStride = output.stride(0);
    params.rows = static_cast<int32_t>(rows);
    params.width = static_cast<int32_t>(width);
    params.publishedWidth = static_cast<int32_t>(pubWidth);
    params.enablePdl = enablePdl;
    if (published)
    {
        params.published = published->data_ptr<int32_t>();
        params.sparseIds = sparseIds->data_ptr<int32_t>();
        params.sparseCounts = sparseCounts->data_ptr<int32_t>();
        params.publishedStride = published->stride(0);
        params.sparseStride = sparseIds->stride(0);
    }
    csa2::runBlockSelect(params, at::cuda::getCurrentCUDAStream(device.index()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2CandBucketedTopkSm103(
    at::Tensor const& logits, at::Tensor const& valid, at::Tensor const& visible, at::Tensor& output, bool enablePdl)
{
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.dim() == 2 && logits.size(0) > 0
            && logits.size(0) <= 16 && logits.size(1) > 0 && logits.size(1) <= csa2::kCandBucketedTopkMaxWidth
            && logits.size(1) % 4 == 0 && logits.stride(1) == 1 && logits.stride(0) % 4 == 0
            && isAlignedPtr(logits.data_ptr(), 16),
        "csa2_cand_bucketed_topk_sm103: expected 16-B aligned FP32 logits [1..16, width <= ",
        csa2::kCandBucketedTopkMaxWidth, "]");
    auto const rows = logits.size(0);
    auto const width = logits.size(1);
    TORCH_CHECK(valid.device() == logits.device() && valid.scalar_type() == at::kBool && valid.dim() == 2
            && valid.stride(1) == 1 && valid.size(0) == rows && valid.size(1) >= (width + 63) / 64,
        "csa2_cand_bucketed_topk_sm103: expected bool page validity [rows, ceil(width / 64)]");
    TORCH_CHECK(visible.device() == logits.device() && visible.scalar_type() == at::kInt && visible.is_contiguous()
            && visible.numel() == rows,
        "csa2_cand_bucketed_topk_sm103: expected contiguous int32 visibility [rows]");
    TORCH_CHECK(output.device() == logits.device() && output.scalar_type() == at::kInt && output.dim() == 2
            && output.size(0) == rows && output.size(1) > 0 && output.size(1) <= 2048 && output.stride(1) == 1
            && (rows == 1 || output.stride(0) >= output.size(1)),
        "csa2_cand_bucketed_topk_sm103: expected int32 output [rows, 1..2048]");
    c10::cuda::CUDAGuard const guard(logits.device());
    TORCH_CHECK(csa2::isSupported(), "csa2_cand_bucketed_topk_sm103 requires an SM103 GPU and sm_103a build");
    csa2::runCandBucketedTopk({.logits = logits.data_ptr<float>(),
                                  .validPages = valid.data_ptr<bool>(),
                                  .visible = visible.data_ptr<int32_t>(),
                                  .out = output.data_ptr<int32_t>(),
                                  .logitStride = logits.stride(0),
                                  .validStride = valid.stride(0),
                                  .outStride = output.stride(0),
                                  .rows = static_cast<int32_t>(rows),
                                  .width = static_cast<int32_t>(width),
                                  .topK = static_cast<int32_t>(output.size(1)),
                                  .enablePdl = enablePdl},
        at::cuda::getCurrentCUDAStream(logits.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::optional<at::Tensor> csa2SparsePagedMqaLogitsSm103(at::Tensor const& q, at::Tensor const& scales,
    at::Tensor const& pages, at::Tensor const& weights, at::Tensor const& schedule, int64_t blocks, int64_t numSms,
    bool enablePdl)
{
    TORCH_CHECK(q.is_cuda(), "csa2_fp4_paged_sparse_mqa_logits_sm103 requires CUDA inputs");
    c10::cuda::CUDAGuard const guard(q.device());
    if (!csa2::sparsePagedMqaSupported() || (numSms != 148 && numSms != 152)
        || numSms > at::cuda::getCurrentDeviceProperties()->multiProcessorCount)
    {
        return std::nullopt;
    }

    TORCH_CHECK(q.dim() == 3 && q.size(0) >= 1024 && q.size(0) <= 8192 && q.size(1) == 32 && q.size(2) == 64
            && q.is_contiguous() && q.scalar_type() == at::kChar && isAlignedPtr(q.data_ptr(), 16),
        "csa2_fp4_paged_sparse_mqa_logits_sm103: expected aligned packed FP4 queries [1024..8192, 32, 64]");
    auto const rows = q.size(0);
    TORCH_CHECK(scales.device() == q.device() && scales.scalar_type() == at::kInt && scales.is_contiguous()
            && scales.dim() == 2 && scales.size(0) == rows && scales.size(1) == 32
            && isAlignedPtr(scales.data_ptr(), 16),
        "csa2_fp4_paged_sparse_mqa_logits_sm103: expected aligned contiguous int32 query scales [rows, 32]");
    TORCH_CHECK(pages.device() == q.device() && pages.scalar_type() == at::kByte && pages.dim() == 4
            && pages.size(0) > 0 && pages.size(1) == 64 && pages.size(2) == 1 && pages.size(3) == 68
            && pages.stride(1) == 68 && pages.stride(3) == 1 && pages.stride(0) >= 64 * 68
            && pages.stride(0) <= std::numeric_limits<int32_t>::max() && pages.stride(0) % 16 == 0
            && isAlignedPtr(pages.data_ptr(), 16),
        "csa2_fp4_paged_sparse_mqa_logits_sm103: expected aligned native byte pages [pages, 64, 1, 68]");
    TORCH_CHECK(weights.device() == q.device() && weights.scalar_type() == at::kBFloat16 && weights.dim() == 2
            && weights.size(0) == rows && weights.size(1) == 32 && weights.stride(1) == 1 && weights.stride(0) % 8 == 0
            && isAlignedPtr(weights.data_ptr(), 16),
        "csa2_fp4_paged_sparse_mqa_logits_sm103: expected aligned BF16 weights [rows, 32]");
    TORCH_CHECK(blocks > 0 && blocks <= 2048 && blocks % 4 == 0,
        "csa2_fp4_paged_sparse_mqa_logits_sm103: expected 1..2048 sparse blocks, in multiples of four");
    // DeepGEMM's metadata allocation for 640-token splits. The device also checks its header.
    auto const maxSplits = rows * ((blocks + 79) / 80);
    auto const maxEntries = ((maxSplits + numSms - 1) / numSms) * numSms;
    TORCH_CHECK(schedule.device() == q.device() && schedule.scalar_type() == at::kByte && schedule.dim() == 1
            && schedule.is_contiguous() && isAlignedPtr(schedule.data_ptr(), 16),
        "csa2_fp4_paged_sparse_mqa_logits_sm103: expected matching DeepGEMM paged schedule");
    if (schedule.numel() != 16 + maxSplits * (16 + 80 * 8) + maxEntries * 16)
    {
        return std::nullopt;
    }
    auto const width = blocks * 8;
    auto const stride = (width + 511) / 512 * 512;
    auto logits = at::empty({rows, stride}, q.options().dtype(at::kBFloat16));
    auto counter = at::zeros({1}, q.options().dtype(at::kInt));
    csa2::runSparsePagedMqa({.q = static_cast<uint8_t const*>(q.data_ptr()),
                                .scales = scales.data_ptr<int32_t>(),
                                .weights = static_cast<uint16_t const*>(weights.data_ptr()),
                                .pages = pages.data_ptr<uint8_t>(),
                                .schedule = schedule.data_ptr<uint8_t>(),
                                .logits = static_cast<uint16_t*>(logits.data_ptr()),
                                .tailCursor = static_cast<uint32_t*>(counter.data_ptr()),
                                .rows = static_cast<int32_t>(rows),
                                .logitsStride = static_cast<int32_t>(stride),
                                .pageStride = static_cast<int32_t>(pages.stride(0)),
                                .blocks = static_cast<int32_t>(blocks),
                                .weightStride = weights.stride(0),
                                .enablePdl = enablePdl},
        static_cast<int32_t>(numSms), at::cuda::getCurrentCUDAStream(q.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits.narrow(1, 0, width);
}

void csa2SparseTopkBlocksSm103(at::Tensor const& logits, at::Tensor const& counts, at::Tensor const& sparseBlocks,
    at::Tensor& output, bool enablePdl)
{
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kBFloat16 && logits.dim() == 2
            && logits.size(1) == csa2::kSparseTopkWidth && logits.stride(1) == 1 && (logits.stride(0) & 15) == 0
            && isAlignedPtr(logits.data_ptr(), 32),
        "csa2_sparse_topk_blocks_sm103: logits must be 32-B aligned CUDA BF16 [rows, 16384] with stride(0) % 16 == 0");
    int64_t const rows = logits.size(0);
    TORCH_CHECK(counts.is_cuda() && counts.device() == logits.device() && counts.scalar_type() == at::kInt
            && counts.is_contiguous() && counts.numel() == rows,
        "csa2_sparse_topk_blocks_sm103: counts must be contiguous CUDA int32 [rows]");
    TORCH_CHECK(sparseBlocks.is_cuda() && sparseBlocks.device() == logits.device()
            && sparseBlocks.scalar_type() == at::kInt && sparseBlocks.dim() == 2 && sparseBlocks.size(0) == rows
            && sparseBlocks.size(1) >= csa2::kSparseTopkWidth / 8 && sparseBlocks.stride(1) == 1,
        "csa2_sparse_topk_blocks_sm103: sparse_blocks must be CUDA int32 [rows, >=2048] with unit column stride");
    TORCH_CHECK(output.is_cuda() && output.device() == logits.device() && output.scalar_type() == at::kInt
            && output.dim() == 2 && output.size(0) == rows && output.size(1) == csa2::kSparseTopkK
            && output.stride(1) == 1 && (output.stride(0) & 3) == 0
            && (rows <= 1 || output.stride(0) >= csa2::kSparseTopkK) && isAlignedPtr(output.data_ptr(), 16),
        "csa2_sparse_topk_blocks_sm103: output must be 16-B aligned CUDA int32 [rows, 512] with stride(0) % 4 == 0 and "
        "non-overlapping rows");
    if (rows == 0)
    {
        return;
    }
    c10::cuda::CUDAGuard const deviceGuard(logits.device());
    TORCH_CHECK(csa2::isSupported(), "csa2_sparse_topk_blocks_sm103 requires an SM103 GPU and an sm_103a build");

    csa2::SparseTopkBlocksParams params{};
    params.logits = static_cast<uint16_t const*>(logits.data_ptr());
    params.counts = counts.data_ptr<int32_t>();
    params.sparseBlocks = sparseBlocks.data_ptr<int32_t>();
    params.out = output.data_ptr<int32_t>();
    params.logitStride = logits.stride(0);
    params.blkStride = sparseBlocks.stride(0);
    params.outStride = output.stride(0);
    params.rows = static_cast<int32_t>(rows);
    params.enablePdl = enablePdl;

    csa2::runSparseTopkBlocks(params, at::cuda::getCurrentCUDAStream(logits.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2MappedRadixTopkSm103(
    at::Tensor const& scores, at::Tensor const& counts, at::Tensor const& positions, at::Tensor& output, bool enablePdl)
{
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kBFloat16 && scores.dim() == 2 && scores.stride(1) == 1
            && (scores.stride(0) & 7) == 0 && isAlignedPtr(scores.data_ptr(), 16),
        "csa2_mapped_radix_topk_sm103: scores must be 16-B aligned CUDA BF16 [rows, width] with stride(0) % 8 == 0");
    int64_t const rows = scores.size(0);
    int64_t const width = scores.size(1);
    TORCH_CHECK(width > 0 && width <= csa2::kSparseTopkWidth && (width % 8) == 0,
        "csa2_mapped_radix_topk_sm103: width must be a multiple of 8 in (0, 16384]");
    TORCH_CHECK(counts.is_cuda() && counts.device() == scores.device() && counts.scalar_type() == at::kInt
            && counts.is_contiguous() && counts.numel() == rows,
        "csa2_mapped_radix_topk_sm103: counts must be contiguous CUDA int32 [rows]");
    TORCH_CHECK(positions.is_cuda() && positions.device() == scores.device() && positions.scalar_type() == at::kInt
            && positions.dim() == 2 && positions.size(0) == rows && positions.size(1) >= width
            && positions.stride(1) == 1,
        "csa2_mapped_radix_topk_sm103: positions must be CUDA int32 [rows, >=width] with unit column stride");
    TORCH_CHECK(output.is_cuda() && output.device() == scores.device() && output.scalar_type() == at::kInt
            && output.dim() == 2 && output.size(0) == rows && output.size(1) == csa2::kSparseTopkK
            && output.is_contiguous(),
        "csa2_mapped_radix_topk_sm103: output must be contiguous CUDA int32 [rows, 512]");
    if (rows == 0)
    {
        return;
    }
    c10::cuda::CUDAGuard const deviceGuard(scores.device());
    TORCH_CHECK(csa2::isSupported(), "csa2_mapped_radix_topk_sm103 requires an SM103 GPU and an sm_103a build");

    csa2::MappedRadixTopkParams params{};
    params.scores = static_cast<uint16_t const*>(scores.data_ptr());
    params.counts = counts.data_ptr<int32_t>();
    params.positions = positions.data_ptr<int32_t>();
    params.out = output.data_ptr<int32_t>();
    params.scoreStride = scores.stride(0);
    params.posStride = positions.stride(0);
    params.rows = static_cast<int32_t>(rows);
    params.width = static_cast<int32_t>(width);
    params.topK = csa2::kSparseTopkK;
    params.enablePdl = enablePdl;

    csa2::runMappedRadixTopk(params, at::cuda::getCurrentCUDAStream(scores.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2PreMqaMetadataSm103(at::Tensor const& table, at::Tensor const& tokenRequests, at::Tensor const& decodeVisible,
    int64_t contextRequests, int64_t pagesPerSourcePage, at::Tensor& blocks, at::Tensor& context, at::Tensor& visible,
    at::Tensor& valid, std::optional<at::Tensor> const& maskedBlocks, std::optional<at::Tensor> const& requestContext,
    std::optional<at::Tensor> const& schedule, int64_t nextN, int64_t numSms, int64_t splitKv, bool splitHeads,
    bool enablePdl)
{
    int64_t const count = blocks.size(0);
    if (count <= 0)
    {
        return;
    }
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == at::kInt && table.dim() == 2 && table.stride(1) == 1,
        "csa2_pre_mqa_metadata_sm103: table must be CUDA int32 [requests, pages] with unit column stride");
    TORCH_CHECK(tokenRequests.is_cuda() && tokenRequests.device() == table.device()
            && tokenRequests.scalar_type() == at::kLong && tokenRequests.is_contiguous()
            && tokenRequests.numel() == count,
        "csa2_pre_mqa_metadata_sm103: token_requests must be contiguous CUDA int64 [count]");
    TORCH_CHECK(decodeVisible.is_cuda() && decodeVisible.device() == table.device()
            && decodeVisible.scalar_type() == at::kLong && decodeVisible.is_contiguous()
            && decodeVisible.numel() == count,
        "csa2_pre_mqa_metadata_sm103: decode_visible must be contiguous CUDA int64 [count]");
    TORCH_CHECK(blocks.is_cuda() && blocks.device() == table.device() && blocks.scalar_type() == at::kInt
            && blocks.dim() == 2 && blocks.stride(1) == 1 && (count <= 1 || blocks.stride(0) >= blocks.size(1)),
        "csa2_pre_mqa_metadata_sm103: blocks must be CUDA int32 [count, pages] with unit column stride and "
        "non-overlapping rows");
    TORCH_CHECK(context.is_cuda() && context.device() == table.device() && context.scalar_type() == at::kInt
            && context.is_contiguous() && context.numel() == count,
        "csa2_pre_mqa_metadata_sm103: context must be contiguous CUDA int32 [count]");
    TORCH_CHECK(visible.is_cuda() && visible.device() == table.device() && visible.scalar_type() == at::kInt
            && visible.is_contiguous() && visible.numel() == count,
        "csa2_pre_mqa_metadata_sm103: visible must be contiguous CUDA int32 [count]");
    TORCH_CHECK(valid.is_cuda() && valid.device() == table.device()
            && (valid.scalar_type() == at::kBool || valid.scalar_type() == at::kByte) && valid.dim() == 2
            && valid.sizes() == blocks.sizes() && valid.stride(1) == 1
            && (count <= 1 || valid.stride(0) >= valid.size(1)),
        "csa2_pre_mqa_metadata_sm103: valid must be CUDA bool/uint8 matching blocks shape with unit column stride and "
        "non-overlapping rows");
    TORCH_CHECK(nextN >= 1 && (count % nextN) == 0 && pagesPerSourcePage >= 1 && splitKv >= 1,
        "csa2_pre_mqa_metadata_sm103: invalid next_n, pages_per_source_page, or split_kv");

    bool const emitSched = schedule.has_value();
    if (emitSched)
    {
        TORCH_CHECK(numSms > 0 && numSms <= 255 && (count / nextN) <= 256,
            "csa2_pre_mqa_metadata_sm103: schedule emission requires 0 < num_sms <= 255 and count/next_n <= 256");
        TORCH_CHECK(schedule->is_cuda() && schedule->device() == table.device() && schedule->scalar_type() == at::kInt
                && schedule->is_contiguous() && schedule->numel() >= (numSms + 1) * 2,
            "csa2_pre_mqa_metadata_sm103: schedule must be contiguous CUDA int32 [num_sms + 1, 2]");
    }
    if (splitHeads)
    {
        TORCH_CHECK(requestContext.has_value() && requestContext->is_cuda()
                && requestContext->device() == table.device() && requestContext->scalar_type() == at::kInt
                && requestContext->is_contiguous() && requestContext->numel() == (count / nextN),
            "csa2_pre_mqa_metadata_sm103: split_heads requires contiguous CUDA int32 request_context [count/next_n]");
    }
    bool const hasMasked = maskedBlocks.has_value();
    if (hasMasked)
    {
        TORCH_CHECK(maskedBlocks->is_cuda() && maskedBlocks->device() == table.device()
                && maskedBlocks->scalar_type() == at::kInt && maskedBlocks->dim() == 2
                && maskedBlocks->sizes() == blocks.sizes() && maskedBlocks->stride(1) == 1
                && (count <= 1 || maskedBlocks->stride(0) >= maskedBlocks->size(1)),
            "csa2_pre_mqa_metadata_sm103: masked_blocks must be CUDA int32 matching blocks shape with non-overlapping "
            "rows");
    }

    c10::cuda::CUDAGuard const deviceGuard(table.device());
    TORCH_CHECK(csa2::isSupported(), "csa2_pre_mqa_metadata_sm103 requires an SM103 GPU and an sm_103a build");

    bool const bAln = isAlignedPtr(blocks.data_ptr(), 16) && ((blocks.stride(0) & 3) == 0);
    bool const vAln = isAlignedPtr(valid.data_ptr(), 4) && ((valid.stride(0) & 3) == 0);
    bool const mAln
        = !hasMasked || (isAlignedPtr(maskedBlocks->data_ptr(), 16) && ((maskedBlocks->stride(0) & 3) == 0));

    csa2::PreMqaMetadataParams params{};
    params.table = table.data_ptr<int32_t>();
    params.tokenReq = tokenRequests.data_ptr<int64_t>();
    params.decodeVis = decodeVisible.data_ptr<int64_t>();
    params.blocks = blocks.data_ptr<int32_t>();
    params.maskedBlocks = hasMasked ? maskedBlocks->data_ptr<int32_t>() : nullptr;
    params.ctx = context.data_ptr<int32_t>();
    params.vis = visible.data_ptr<int32_t>();
    params.valid = static_cast<uint8_t*>(valid.data_ptr());
    params.reqCtx = (splitHeads && requestContext.has_value()) ? requestContext->data_ptr<int32_t>() : nullptr;
    params.schedule = emitSched ? schedule->data_ptr<int32_t>() : nullptr;
    params.tableStride = (table.size(0) > 1) ? table.stride(0) : table.size(1);
    params.blocksStride = blocks.stride(0);
    params.maskedStride = hasMasked ? maskedBlocks->stride(0) : 0;
    params.validStride = valid.stride(0);
    params.count = static_cast<int32_t>(count);
    params.requestCount = static_cast<int32_t>(table.size(0));
    params.sourcePages = static_cast<int32_t>(table.size(1));
    params.contextRequests = static_cast<int32_t>(contextRequests);
    params.pageCapacity = static_cast<int32_t>(blocks.size(1));
    params.pps = static_cast<int32_t>(pagesPerSourcePage);
    params.nextN = static_cast<int32_t>(nextN);
    params.numSms = static_cast<int32_t>(numSms);
    params.splitKv = static_cast<int32_t>(splitKv);
    params.splitHeads = splitHeads && requestContext.has_value();
    params.emitSchedule = emitSched;
    params.vec4Ok = bAln && vAln;
    params.maskedVec4Ok = mAln;
    params.enablePdl = enablePdl;

    csa2::runPreMqaMetadata(params, at::cuda::getCurrentCUDAStream(table.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2ReindexSelectSm103(at::Tensor const& q, at::Tensor const& sfQ, at::Tensor const& weights,
    at::Tensor const& pages, at::Tensor const& table, at::Tensor const& rowRequests, at::Tensor const& blocks,
    at::Tensor const& counts, at::Tensor const& positions, at::Tensor& output, bool enablePdl)
{
    int64_t const rows = q.size(0);
    TORCH_CHECK(rows >= 0 && rows <= csa2::kReindexMaxRows, "csa2_reindex_select_sm103: rows must be in [0, ",
        csa2::kReindexMaxRows, "]");
    if (rows == 0)
    {
        return;
    }
    TORCH_CHECK(q.is_cuda() && q.is_contiguous() && isAlignedPtr(q.data_ptr(), 16) && q.dim() == 3
            && q.size(1) == csa2::kReindexHeads && q.size(2) == 64
            && (q.scalar_type() == at::kByte || q.scalar_type() == at::kChar || q.scalar_type() == at::kFloat8_e4m3fn),
        "csa2_reindex_select_sm103: q must be 16-B aligned contiguous CUDA [rows, 32, 64] 1-byte tensor");
    TORCH_CHECK(sfQ.is_cuda() && sfQ.device() == q.device() && sfQ.scalar_type() == at::kInt && sfQ.is_contiguous()
            && sfQ.numel() == rows * csa2::kReindexHeads,
        "csa2_reindex_select_sm103: sf_q must be contiguous CUDA int32 [rows, 32]");
    TORCH_CHECK(weights.is_cuda() && weights.device() == q.device() && weights.scalar_type() == at::kBFloat16
            && weights.is_contiguous() && weights.numel() == rows * csa2::kReindexHeads,
        "csa2_reindex_select_sm103: weights must be contiguous CUDA BF16 [rows, 32]");
    TORCH_CHECK(pages.is_cuda() && pages.device() == q.device() && pages.dim() == 4
            && pages.size(1) == csa2::kIndexPageRows && pages.stride(1) == 68 && pages.stride(3) == 1
            && isAlignedPtr(pages.data_ptr(), 16),
        "csa2_reindex_select_sm103: pages must be 16-B aligned native [P, 64, 1, 68] index pages");
    TORCH_CHECK(table.is_cuda() && table.device() == q.device() && table.scalar_type() == at::kInt && table.dim() == 2
            && table.size(0) >= rows && table.stride(1) == 1,
        "csa2_reindex_select_sm103: table must be CUDA int32 [>=rows, cols] with unit column stride");
    TORCH_CHECK(rowRequests.is_cuda() && rowRequests.device() == q.device() && rowRequests.scalar_type() == at::kInt
            && rowRequests.is_contiguous() && rowRequests.numel() == rows,
        "csa2_reindex_select_sm103: row_requests must be contiguous CUDA int32 [rows]");
    TORCH_CHECK(blocks.is_cuda() && blocks.device() == q.device() && blocks.scalar_type() == at::kInt
            && blocks.dim() == 2 && blocks.size(0) == rows && blocks.size(1) >= csa2::kReindexWidth / 8
            && blocks.stride(1) == 1,
        "csa2_reindex_select_sm103: blocks must be CUDA int32 [rows, >=2048] with unit column stride");
    TORCH_CHECK(counts.is_cuda() && counts.device() == q.device() && counts.scalar_type() == at::kInt
            && counts.is_contiguous() && counts.numel() == rows,
        "csa2_reindex_select_sm103: counts must be contiguous CUDA int32 [rows]");
    TORCH_CHECK(positions.is_cuda() && positions.device() == q.device() && positions.scalar_type() == at::kInt
            && positions.dim() == 2 && positions.size(0) == rows && positions.size(1) >= csa2::kReindexWidth
            && positions.stride(1) == 1 && (positions.stride(0) & 3) == 0 && isAlignedPtr(positions.data_ptr(), 16),
        "csa2_reindex_select_sm103: positions must be 16-B aligned CUDA int32 [rows, >=16384]");
    TORCH_CHECK(output.is_cuda() && output.device() == q.device() && output.scalar_type() == at::kInt
            && output.is_contiguous() && output.dim() == 2 && output.size(0) == rows
            && output.size(1) == csa2::kReindexTopK,
        "csa2_reindex_select_sm103: output must be contiguous CUDA int32 [rows, 512]");

    c10::cuda::CUDAGuard const deviceGuard(q.device());
    TORCH_CHECK(csa2::isSupported(), "csa2_reindex_select_sm103 requires an SM103 GPU and an sm_103a build");

    csa2::ReindexSelectParams params{};
    params.q = static_cast<uint8_t const*>(q.data_ptr());
    params.sfQ = sfQ.data_ptr<int32_t>();
    params.weights = static_cast<uint32_t const*>(weights.data_ptr());
    params.pages = static_cast<uint8_t const*>(pages.data_ptr());
    params.table = table.data_ptr<int32_t>();
    params.rowRequests = rowRequests.data_ptr<int32_t>();
    params.blocks = blocks.data_ptr<int32_t>();
    params.counts = counts.data_ptr<int32_t>();
    params.positions = positions.data_ptr<int32_t>();
    params.out = output.data_ptr<int32_t>();
    params.rows = static_cast<int32_t>(rows);
    params.tableStride = static_cast<int32_t>(table.stride(0));
    params.blocksStride = static_cast<int32_t>(blocks.stride(0));
    params.posStride = static_cast<int32_t>(positions.stride(0));
    params.pageStride = pages.stride(0);
    params.enablePdl = enablePdl;

    csa2::runReindexSelect(params, at::cuda::getCurrentCUDAStream(q.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2StageCompactDedupSm103(at::Tensor const& swaSlots, at::Tensor const& mainLogical, at::Tensor const& requests,
    at::Tensor const& visible, at::Tensor const& table, at::Tensor& reuseSwaTag, at::Tensor& srcDesc,
    at::Tensor& ownBlocks, at::Tensor& lengths, at::Tensor& indices, int64_t count, int64_t swaWidth, int64_t mainWidth,
    int64_t capacity, int64_t swaCapacity, int64_t mainCapacity, int64_t pageSize, int64_t maxPositions,
    int64_t bankExtra, bool enablePdl)
{
    if (count <= 0)
    {
        return;
    }
    TORCH_CHECK(swaWidth >= 0 && swaWidth <= 128 && mainWidth > 0 && mainWidth <= 512 && capacity >= 128,
        "csa2_stage_compact_dedup_sm103: requires swa_width <= 128, 0 < main_width <= 512, capacity >= 128");
    TORCH_CHECK(pageSize > 0 && (pageSize & (pageSize - 1)) == 0 && pageSize < (1LL << 30),
        "csa2_stage_compact_dedup_sm103: page_size must be a power of two");
    TORCH_CHECK(swaCapacity < (1LL << 30) && mainCapacity < (1LL << 30),
        "csa2_stage_compact_dedup_sm103: pool capacities must fit in 30 bits");
    TORCH_CHECK(swaSlots.is_cuda() && swaSlots.scalar_type() == at::kLong && swaSlots.dim() == 2
            && swaSlots.stride(1) == 1 && swaSlots.size(0) >= count && swaSlots.size(1) >= swaWidth,
        "csa2_stage_compact_dedup_sm103: swa_slots must be CUDA int64 [>=count, >=swa_width] with unit column stride");
    TORCH_CHECK(mainLogical.is_cuda() && mainLogical.device() == swaSlots.device()
            && mainLogical.scalar_type() == at::kInt && mainLogical.dim() == 2 && mainLogical.stride(1) == 1
            && mainLogical.size(0) >= count && mainLogical.size(1) >= mainWidth,
        "csa2_stage_compact_dedup_sm103: main_logical must be CUDA int32 [>=count, >=main_width]");
    bool const reqI64 = requests.scalar_type() == at::kLong;
    TORCH_CHECK(requests.is_cuda() && requests.device() == swaSlots.device()
            && (reqI64 || requests.scalar_type() == at::kInt) && requests.is_contiguous() && requests.numel() >= count,
        "csa2_stage_compact_dedup_sm103: requests must be contiguous CUDA int64 or int32 [>=count]");
    TORCH_CHECK(visible.is_cuda() && visible.device() == swaSlots.device() && visible.scalar_type() == at::kLong
            && visible.is_contiguous() && visible.numel() >= count,
        "csa2_stage_compact_dedup_sm103: visible must be contiguous CUDA int64 [>=count]");
    TORCH_CHECK(table.is_cuda() && table.device() == swaSlots.device() && table.scalar_type() == at::kInt
            && table.dim() == 2 && table.stride(1) == 1,
        "csa2_stage_compact_dedup_sm103: table must be CUDA int32 2D with unit column stride");
    TORCH_CHECK(reuseSwaTag.is_cuda() && reuseSwaTag.device() == swaSlots.device()
            && reuseSwaTag.scalar_type() == at::kInt && reuseSwaTag.dim() == 2 && reuseSwaTag.stride(1) == 1
            && reuseSwaTag.size(0) >= count && reuseSwaTag.size(1) >= capacity
            && (count <= 1 || reuseSwaTag.stride(0) >= capacity),
        "csa2_stage_compact_dedup_sm103: reuse_swa_tag must be CUDA int32 [>=count, >=capacity] with non-overlapping "
        "rows");
    TORCH_CHECK(srcDesc.is_cuda() && srcDesc.device() == swaSlots.device() && srcDesc.scalar_type() == at::kInt
            && srcDesc.dim() == 2 && srcDesc.stride(1) == 1 && srcDesc.size(0) >= count && srcDesc.size(1) >= capacity
            && (count <= 1 || srcDesc.stride(0) >= capacity),
        "csa2_stage_compact_dedup_sm103: src_desc must be CUDA int32 [>=count, >=capacity] with non-overlapping rows");
    TORCH_CHECK(ownBlocks.is_cuda() && ownBlocks.device() == swaSlots.device() && ownBlocks.scalar_type() == at::kInt
            && ownBlocks.is_contiguous() && ownBlocks.numel() >= count,
        "csa2_stage_compact_dedup_sm103: own_blocks must be contiguous CUDA int32 [>=count]");
    TORCH_CHECK(lengths.is_cuda() && lengths.device() == swaSlots.device() && lengths.scalar_type() == at::kInt
            && lengths.is_contiguous() && lengths.numel() >= count,
        "csa2_stage_compact_dedup_sm103: lengths must be contiguous CUDA int32 [>=count]");
    TORCH_CHECK(indices.is_cuda() && indices.device() == swaSlots.device() && indices.scalar_type() == at::kInt
            && indices.dim() == 2 && indices.stride(1) == 1 && indices.size(0) >= count && indices.size(1) >= capacity
            && (count <= 1 || indices.stride(0) >= capacity),
        "csa2_stage_compact_dedup_sm103: indices must be CUDA int32 [>=count, >=capacity] with non-overlapping rows");

    c10::cuda::CUDAGuard const deviceGuard(swaSlots.device());
    TORCH_CHECK(csa2::isSupported(), "csa2_stage_compact_dedup_sm103 requires an SM103 GPU and an sm_103a build");

    int32_t pshift = 0;
    while ((int64_t{1} << pshift) < pageSize)
    {
        ++pshift;
    }

    bool const block8Aligned = isAlignedPtr(mainLogical.data_ptr(), 16) && ((mainLogical.stride(0) & 3) == 0)
        && isAlignedPtr(srcDesc.data_ptr(), 16) && ((srcDesc.stride(0) & 3) == 0)
        && isAlignedPtr(indices.data_ptr(), 16) && ((indices.stride(0) & 3) == 0);

    csa2::StageCompactDedupParams params{};
    params.swaSlots = swaSlots.data_ptr<int64_t>();
    params.mainLogical = mainLogical.data_ptr<int32_t>();
    params.requests = requests.data_ptr();
    params.visible = visible.data_ptr<int64_t>();
    params.table = table.data_ptr<int32_t>();
    params.reuseSwaTag = reuseSwaTag.data_ptr<int32_t>();
    params.srcDesc = srcDesc.data_ptr<int32_t>();
    params.ownBlocks = ownBlocks.data_ptr<int32_t>();
    params.lengths = lengths.data_ptr<int32_t>();
    params.indices = indices.data_ptr<int32_t>();
    params.swaRowStride = swaSlots.stride(0);
    params.mainRowStride = mainLogical.stride(0);
    params.rtagRowStride = reuseSwaTag.stride(0);
    params.descRowStride = srcDesc.stride(0);
    params.idxRowStride = indices.stride(0);
    params.swaCapacity = swaCapacity;
    params.mainCapacity = mainCapacity;
    params.tableRows = static_cast<int32_t>(table.size(0));
    params.tableCols = static_cast<int32_t>(table.size(1));
    params.tableStride = table.stride(0);
    params.pageShift = pshift;
    params.pageMask = static_cast<int32_t>(pageSize - 1);
    params.maxPositions = maxPositions;
    params.bankExtra = static_cast<int32_t>(bankExtra);
    params.count = static_cast<int32_t>(count);
    params.swaWidth = static_cast<int32_t>(swaWidth);
    params.mainWidth = static_cast<int32_t>(mainWidth);
    params.capacity = static_cast<int32_t>(capacity);
    params.requestsInt64 = reqI64;
    params.block8Aligned = block8Aligned;
    params.enablePdl = enablePdl;

    csa2::runStageCompactDedup(params, at::cuda::getCurrentCUDAStream(swaSlots.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void csa2StageDequantSm103(at::Tensor const& swaPool, at::Tensor const& mainPool, at::Tensor const& swaSlots,
    at::Tensor const& srcDesc, at::Tensor const& reuseSwaTag, at::Tensor const& ownBlocks, at::Tensor& primary,
    at::Tensor& extra, at::Tensor& counter, at::Tensor const& quantScale, at::Tensor& stagedScales,
    at::Tensor const& qDequantScale, at::Tensor const& dequantScale, at::Tensor& bmm1Scale, at::Tensor& bmm2Scale,
    int64_t count, int64_t swaWidth, int64_t capacity, int64_t slot, double softmaxScale, bool reuse, bool earlyTrigger,
    bool pdlWait, std::optional<at::Tensor> const& qFixupTarget, std::optional<at::Tensor> const& qFixupScale)
{
    if (count <= 0 || capacity <= 0)
    {
        return;
    }
    TORCH_CHECK(swaPool.is_cuda() && swaPool.dim() == 2 && swaPool.stride(1) == 1 && swaPool.element_size() == 1
            && swaPool.size(1) >= 528 && isAlignedPtr(swaPool.data_ptr(), 16) && (swaPool.stride(0) & 15) == 0,
        "csa2_stage_dequant_sm103: swa_pool must be 16-B aligned 1-byte CUDA 2D [N, >=528] with stride(0) % 16 == 0");
    TORCH_CHECK(mainPool.is_cuda() && mainPool.device() == swaPool.device() && mainPool.dim() == 2
            && mainPool.stride(1) == 1 && mainPool.element_size() == 1 && mainPool.size(1) >= 288
            && isAlignedPtr(mainPool.data_ptr(), 16) && (mainPool.stride(0) & 15) == 0,
        "csa2_stage_dequant_sm103: main_pool must be 16-B aligned 1-byte CUDA 2D [N, >=288] with stride(0) % 16 == 0");
    TORCH_CHECK(swaSlots.is_cuda() && swaSlots.device() == swaPool.device() && swaSlots.scalar_type() == at::kLong
            && swaSlots.dim() == 2 && swaSlots.stride(1) == 1 && swaSlots.size(0) >= count
            && swaSlots.size(1) >= swaWidth,
        "csa2_stage_dequant_sm103: swa_slots must be CUDA int64 [>=count, >=swa_width] with unit column stride");
    TORCH_CHECK(primary.is_cuda() && primary.device() == swaPool.device() && primary.scalar_type() == at::kFloat8_e4m3fn
            && primary.is_contiguous() && isAlignedPtr(primary.data_ptr(), 32) && primary.dim() == 3
            && primary.size(0) >= count && primary.size(1) == 128 && primary.size(2) == 512,
        "csa2_stage_dequant_sm103: primary must be 32-B aligned contiguous CUDA float8_e4m3fn [>=count, 128, 512]");
    TORCH_CHECK(extra.is_cuda() && extra.device() == swaPool.device() && extra.scalar_type() == at::kFloat8_e4m3fn
            && extra.is_contiguous() && isAlignedPtr(extra.data_ptr(), 32) && extra.dim() == 3 && extra.size(2) == 512
            && (capacity <= 128 || (extra.size(0) >= count && extra.size(1) >= (capacity - 128))),
        "csa2_stage_dequant_sm103: extra must be 32-B aligned contiguous CUDA float8_e4m3fn [>=count, >=capacity-128, "
        "512]");
    TORCH_CHECK(srcDesc.is_cuda() && srcDesc.device() == swaPool.device() && srcDesc.scalar_type() == at::kInt
            && srcDesc.dim() == 2 && srcDesc.stride(1) == 1 && srcDesc.size(0) >= count && srcDesc.size(1) >= capacity,
        "csa2_stage_dequant_sm103: src_desc must be CUDA int32 [>=count, >=capacity] with unit column stride");
    int64_t const minRtagCols = capacity < 128 ? capacity : 128;
    TORCH_CHECK(reuseSwaTag.is_cuda() && reuseSwaTag.device() == swaPool.device()
            && reuseSwaTag.scalar_type() == at::kInt && reuseSwaTag.dim() == 2 && reuseSwaTag.stride(1) == 1
            && reuseSwaTag.size(0) >= count && reuseSwaTag.size(1) >= minRtagCols,
        "csa2_stage_dequant_sm103: reuse_swa_tag must be CUDA int32 [>=count, >=min(capacity, 128)] with unit column "
        "stride");
    TORCH_CHECK(ownBlocks.is_cuda() && ownBlocks.device() == swaPool.device() && ownBlocks.scalar_type() == at::kInt
            && ownBlocks.is_contiguous() && ownBlocks.numel() >= count,
        "csa2_stage_dequant_sm103: own_blocks must be contiguous CUDA int32 [>=count]");
    TORCH_CHECK(counter.is_cuda() && counter.device() == swaPool.device()
            && (counter.scalar_type() == at::kInt || counter.scalar_type() == at::kUInt32) && counter.numel() >= 1,
        "csa2_stage_dequant_sm103: counter must be CUDA int32/uint32 with at least 1 element");
    auto checkScale = [&](at::Tensor const& t, int64_t minElems, char const* name)
    {
        TORCH_CHECK(t.is_cuda() && t.device() == swaPool.device() && t.scalar_type() == at::kFloat && t.is_contiguous()
                && t.numel() >= minElems,
            "csa2_stage_dequant_sm103: ", name, " must be contiguous CUDA float32 with at least ", minElems,
            " element(s)");
    };
    checkScale(quantScale, 1, "quant_scale");
    checkScale(stagedScales, 2, "staged_scales");
    checkScale(qDequantScale, 1, "q_dequant_scale");
    checkScale(dequantScale, 1, "dequant_scale");
    checkScale(bmm1Scale, 2, "bmm1_scale");
    checkScale(bmm2Scale, 1, "bmm2_scale");
    TORCH_CHECK(slot == 0 || slot == 1, "csa2_stage_dequant_sm103: slot must be 0 or 1");

    int32_t qFixupChunks = 0;
    uint8_t* qFixupPtr = nullptr;
    float const* qFixupScalePtr = nullptr;
    if (qFixupTarget.has_value())
    {
        TORCH_CHECK(qFixupScale.has_value(), "csa2_stage_dequant_sm103: q_fixup_target requires q_fixup_scale");
        TORCH_CHECK(qFixupTarget->is_cuda() && qFixupTarget->device() == swaPool.device()
                && qFixupTarget->scalar_type() == at::kFloat8_e4m3fn && qFixupTarget->is_contiguous()
                && (qFixupTarget->numel() % 16) == 0 && isAlignedPtr(qFixupTarget->data_ptr(), 16),
            "csa2_stage_dequant_sm103: q_fixup_target must be 16-B aligned contiguous E4M3 with numel % 16 == 0");
        checkScale(*qFixupScale, 1, "q_fixup_scale");
        qFixupPtr = static_cast<uint8_t*>(qFixupTarget->data_ptr());
        qFixupScalePtr = qFixupScale->data_ptr<float>();
        qFixupChunks = static_cast<int32_t>(qFixupTarget->numel() / 16);
    }

    c10::cuda::CUDAGuard const deviceGuard(swaPool.device());
    TORCH_CHECK(csa2::isSupported(), "csa2_stage_dequant_sm103 requires an SM103 GPU and an sm_103a build");

    csa2::StageDequantParams params{};
    params.swaPool = static_cast<uint8_t const*>(swaPool.data_ptr());
    params.mainPool = static_cast<uint8_t const*>(mainPool.data_ptr());
    params.swaSlots = swaSlots.data_ptr<int64_t>();
    params.srcDesc = srcDesc.data_ptr<int32_t>();
    params.reuseSwaTag = reuseSwaTag.data_ptr<int32_t>();
    params.ownBlocks = ownBlocks.data_ptr<int32_t>();
    params.primary = static_cast<uint8_t*>(primary.data_ptr());
    params.extra = static_cast<uint8_t*>(extra.data_ptr());
    params.counter = static_cast<uint32_t*>(counter.data_ptr());
    params.quantScale = quantScale.data_ptr<float>();
    params.stagedScales = stagedScales.data_ptr<float>();
    params.qDequantScale = qDequantScale.data_ptr<float>();
    params.dequantScale = dequantScale.data_ptr<float>();
    params.bmm1Scale = bmm1Scale.data_ptr<float>();
    params.bmm2Scale = bmm2Scale.data_ptr<float>();
    params.qFixupTarget = qFixupPtr;
    params.qFixupScale = qFixupScalePtr;
    params.swaRowStride = swaSlots.stride(0);
    params.descRowStride = srcDesc.stride(0);
    params.rtagRowStride = reuseSwaTag.stride(0);
    params.swaPoolStride = swaPool.stride(0);
    params.mainPoolStride = mainPool.stride(0);
    params.swaCapacity = swaPool.size(0);
    params.count = static_cast<int32_t>(count);
    params.swaWidth = static_cast<int32_t>(swaWidth);
    params.capacity = static_cast<int32_t>(capacity);
    params.extraRows = static_cast<int32_t>(extra.size(1));
    params.slot = static_cast<int32_t>(slot);
    params.qFixupChunks = qFixupChunks;
    params.softmaxScale = static_cast<float>(softmaxScale);
    params.main32BAligned = isAlignedPtr(mainPool.data_ptr(), 32) && ((mainPool.stride(0) & 31) == 0);
    params.reuse = reuse;
    params.earlyTrigger = earlyTrigger;
    params.pdlWait = pdlWait;

    csa2::runStageDequant(params, at::cuda::getCurrentCUDAStream(swaPool.get_device()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def("csa2_indexer_sm103_supported() -> bool", &tensorrt_llm::torch_ext::csa2IndexerSm103Supported);
    m.def(
        "csa2_block_select_sm103(Tensor logits, Tensor maxima, Tensor valid, Tensor visible, Tensor(a!) output, "
        "Tensor(b!)? published, Tensor(c!)? sparse_ids, Tensor(d!)? sparse_counts, bool enable_pdl) -> ()");
    m.def(
        "csa2_cand_bucketed_topk_sm103(Tensor logits, Tensor valid, Tensor visible, Tensor(a!) output, "
        "bool enable_pdl) -> ()");
    m.def(
        "csa2_fp4_paged_sparse_mqa_logits_sm103(Tensor q, Tensor scales, Tensor pages, Tensor weights, "
        "Tensor schedule, int blocks, int num_sms, bool enable_pdl) -> Tensor?");
    m.def(
        "csa2_sparse_topk_blocks_sm103(Tensor logits, Tensor counts, Tensor sparse_blocks, Tensor(a!) output, "
        "bool enable_pdl) -> ()");
    m.def(
        "csa2_mapped_radix_topk_sm103(Tensor scores, Tensor counts, Tensor positions, Tensor(a!) output, "
        "bool enable_pdl) -> ()");
    m.def(
        "csa2_pre_mqa_metadata_sm103(Tensor table, Tensor token_requests, Tensor decode_visible, "
        "int context_requests, int pages_per_source_page, Tensor(a!) blocks, Tensor(b!) context, "
        "Tensor(c!) visible, Tensor(d!) valid, Tensor(e!)? masked_blocks, Tensor(f!)? request_context, "
        "Tensor(g!)? schedule, int next_n, int num_sms, int split_kv, bool split_heads, bool enable_pdl) -> ()");
    m.def(
        "csa2_reindex_select_sm103(Tensor q, Tensor sf_q, Tensor weights, Tensor pages, Tensor table, "
        "Tensor row_requests, Tensor blocks, Tensor counts, Tensor positions, Tensor(a!) output, "
        "bool enable_pdl) -> ()");
    m.def(
        "csa2_stage_compact_dedup_sm103(Tensor swa_slots, Tensor main_logical, Tensor requests, Tensor visible, "
        "Tensor table, Tensor(a!) reuse_swa_tag, Tensor(b!) src_desc, Tensor(c!) own_blocks, Tensor(d!) lengths, "
        "Tensor(e!) indices, int count, int swa_width, int main_width, int capacity, int swa_capacity, "
        "int main_capacity, int page_size, int max_positions, int bank_extra, bool enable_pdl) -> ()");
    m.def(
        "csa2_stage_dequant_sm103(Tensor swa_pool, Tensor main_pool, Tensor swa_slots, Tensor src_desc, "
        "Tensor reuse_swa_tag, Tensor own_blocks, Tensor(a!) primary, Tensor(b!) extra, Tensor(c!) counter, "
        "Tensor quant_scale, Tensor(d!) staged_scales, Tensor q_dequant_scale, Tensor dequant_scale, "
        "Tensor(e!) bmm1_scale, Tensor(f!) bmm2_scale, int count, int swa_width, int capacity, int slot, "
        "float softmax_scale, bool reuse, bool early_trigger, bool pdl_wait, "
        "Tensor(g!)? q_fixup_target=None, Tensor? q_fixup_scale=None) -> ()");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("csa2_block_select_sm103", &tensorrt_llm::torch_ext::csa2BlockSelectSm103);
    m.impl("csa2_cand_bucketed_topk_sm103", &tensorrt_llm::torch_ext::csa2CandBucketedTopkSm103);
    m.impl("csa2_fp4_paged_sparse_mqa_logits_sm103", &tensorrt_llm::torch_ext::csa2SparsePagedMqaLogitsSm103);
    m.impl("csa2_sparse_topk_blocks_sm103", &tensorrt_llm::torch_ext::csa2SparseTopkBlocksSm103);
    m.impl("csa2_mapped_radix_topk_sm103", &tensorrt_llm::torch_ext::csa2MappedRadixTopkSm103);
    m.impl("csa2_pre_mqa_metadata_sm103", &tensorrt_llm::torch_ext::csa2PreMqaMetadataSm103);
    m.impl("csa2_reindex_select_sm103", &tensorrt_llm::torch_ext::csa2ReindexSelectSm103);
    m.impl("csa2_stage_compact_dedup_sm103", &tensorrt_llm::torch_ext::csa2StageCompactDedupSm103);
    m.impl("csa2_stage_dequant_sm103", &tensorrt_llm::torch_ext::csa2StageDequantSm103);
}
