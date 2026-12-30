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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceTransferPlan.h"

#include "tensorrt_llm/common/assert.h"

#include <algorithm>
#include <limits>

namespace tensorrt_llm::executor::kv_cache::bounce
{

namespace
{
// 32-byte alignment is enough for memory-coalesced vectorized copies and imposes no stricter
// requirement than the underlying registered memory already has.
constexpr std::uint64_t kAlignment = 32ULL;

constexpr std::uint64_t alignUp(std::uint64_t value, std::uint64_t align) noexcept
{
    return (value + align - 1ULL) / align * align;
}

// Build the chunk's coalesced scatter view (see BounceScatterRun). Greedy single pass; per desc,
// try to extend the last run in one of three ways before opening a new one:
//   (a) contiguous growth (count==1): bounce AND dst both continue exactly where the run ends ->
//       grow pieceSize in place. Captures a fully-dense dst (whole chunk -> ONE run).
//   (b) stride latch (count==1, same size): the second desc fixes (dstStride, bounceStride) and the
//       run becomes count=2. Only forward, u32-representable bounce steps latch.
//   (c) stride extension (count>=2): the desc lands exactly one stride past the run's last piece.
//       Captures a uniformly-strided dst (e.g. a head slice into a wider pool -> ONE run).
// Irregular layouts simply break runs (worst case: one count==1 run per desc == the old per-desc
// plan). Correctness never depends on merging.
void buildScatterRuns(BounceChunk& chunk)
{
    auto const n = chunk.dstPtrs.size();
    chunk.scatterRuns.clear();
    for (std::size_t i = 0; i < n; ++i)
    {
        std::uint64_t const dst = chunk.dstPtrs[i];
        std::uint64_t const bounce = chunk.bounceOffsets[i];
        std::uint32_t const size = chunk.sizes[i];
        if (!chunk.scatterRuns.empty())
        {
            auto& r = chunk.scatterRuns.back();
            if (r.count == 1)
            {
                // (a) contiguous growth. Piece size stays within u32 (packedBytes <= 4 GiB - 1 is
                // enforced in build(), but guard the sum explicitly anyway).
                if (dst == r.dstAddr + r.pieceSize && bounce == r.bounceOffset + r.pieceSize
                    && static_cast<std::uint64_t>(r.pieceSize) + size <= std::numeric_limits<std::uint32_t>::max())
                {
                    r.pieceSize += size;
                    continue;
                }
                // (b) stride latch.
                if (size == r.pieceSize && dst > r.dstAddr && bounce > r.bounceOffset
                    && bounce - r.bounceOffset <= std::numeric_limits<std::uint32_t>::max())
                {
                    r.dstStride = dst - r.dstAddr;
                    r.bounceStride = static_cast<std::uint32_t>(bounce - r.bounceOffset);
                    r.count = 2;
                    continue;
                }
            }
            else if (size == r.pieceSize && dst == r.dstAddr + static_cast<std::uint64_t>(r.count) * r.dstStride
                && bounce == r.bounceOffset + static_cast<std::uint64_t>(r.count) * r.bounceStride)
            {
                // (c) stride extension.
                r.count += 1;
                continue;
            }
        }
        chunk.scatterRuns.push_back(BounceScatterRun{bounce, dst, 0, 0, size, 1});
    }
}
} // namespace

BounceTransferPlan BounceTransferPlan::build(TransferDescs const& srcDescs, TransferDescs const& dstDescs,
    std::size_t maxChunkSizeBytes, std::size_t maxDescsPerChunk, std::size_t maxChunks)
{
    BounceTransferPlan plan;
    plan.mDstType = dstDescs.getType();

    auto const& srcVec = srcDescs.getDescs();
    auto const& dstVec = dstDescs.getDescs();
    TLLM_CHECK_WITH_INFO(srcVec.size() == dstVec.size(), "BounceTransferPlan: src/dst desc count mismatch (%zu vs %zu)",
        srcVec.size(), dstVec.size());
    TLLM_CHECK_WITH_INFO(maxChunkSizeBytes > 0 && maxDescsPerChunk > 0 && maxChunks > 0,
        "BounceTransferPlan: maxChunkSizeBytes/maxDescsPerChunk/maxChunks must be > 0");
    // A chunk's packed size flows through 32-bit fields on the wire (Grant.len, WANT chunk sizes,
    // scatter entry size, Posted.writeBytes), so a chunk must fit in 32 bits. Arena offsets are
    // 64-bit (arena may exceed 4 GiB) but a single staging chunk above 4 GiB is nonsensical.
    TLLM_CHECK_WITH_INFO(maxChunkSizeBytes <= std::numeric_limits<std::uint32_t>::max(),
        "BounceTransferPlan: maxChunkSizeBytes (%zu) must be <= 4 GiB (chunk size is 32-bit on the wire)",
        maxChunkSizeBytes);

    if (srcVec.empty())
    {
        return plan; // 0 descs -> 0 chunks
    }

    auto const sourceDeviceId = srcVec.front().getDeviceId();
    auto const destinationDeviceId = dstVec.front().getDeviceId();
    bool const dstIsDram = (dstDescs.getType() == MemoryType::kDRAM);

    // Pre-flight validation and overflow-safe lower bound on emitted chunks before allocating any
    // chunk storage, so tiny maxChunkSizeBytes with large descriptors fails immediately instead of
    // exhausting host memory or exceeding control-plane wire frame limits.
    std::uint64_t totalBytesBound = 0;
    std::size_t nonZeroDescsBound = 0;
    for (std::size_t i = 0; i < srcVec.size(); ++i)
    {
        auto const& src = srcVec[i];
        auto const& dst = dstVec[i];
        std::size_t const len = src.getLen();
        TLLM_CHECK_WITH_INFO(len == dst.getLen(), "BounceTransferPlan: src/dst len mismatch at idx %zu", i);
        TLLM_CHECK_WITH_INFO(src.getDeviceId() == sourceDeviceId,
            "BounceTransferPlan: mixed source device ids are unsupported (idx %zu has %u, expected %u)", i,
            src.getDeviceId(), sourceDeviceId);
        TLLM_CHECK_WITH_INFO(dstIsDram || dst.getDeviceId() == destinationDeviceId,
            "BounceTransferPlan: mixed destination device ids are unsupported (idx %zu has %u, expected %u)", i,
            dst.getDeviceId(), destinationDeviceId);
        TLLM_CHECK_WITH_INFO(len < (1ULL << 32U), "BounceTransferPlan: single desc (%zu B) exceeds 4 GiB", len);
        TLLM_CHECK_WITH_INFO(
            len <= std::numeric_limits<std::uint64_t>::max() - static_cast<std::uint64_t>(src.getAddr())
                && len <= std::numeric_limits<std::uint64_t>::max() - static_cast<std::uint64_t>(dst.getAddr()),
            "BounceTransferPlan: descriptor address wraps at idx %zu", i);
        if (len == 0)
        {
            continue;
        }
        TLLM_CHECK_WITH_INFO(len <= std::numeric_limits<std::uint64_t>::max() - totalBytesBound,
            "BounceTransferPlan: total transfer bytes overflow 64 bits");
        totalBytesBound += len;
        nonZeroDescsBound += 1;
        std::size_t const minChunksByBytes = static_cast<std::size_t>((totalBytesBound - 1) / maxChunkSizeBytes + 1);
        TLLM_CHECK_WITH_INFO(minChunksByBytes <= maxChunks,
            "BounceTransferPlan: transfer requires at least %zu chunks (> maxChunks=%zu; maxChunkSizeBytes=%zu)",
            minChunksByBytes, maxChunks, maxChunkSizeBytes);
    }
    if (nonZeroDescsBound == 0)
    {
        plan.mTotalDescs = srcVec.size();
        return plan;
    }

    BounceChunk current;
    current.dstDeviceId = destinationDeviceId;
    std::uint64_t cursor = 0; // running write offset within the current chunk region (aligned)

    auto flush = [&]()
    {
        if (!current.srcPtrs.empty())
        {
            TLLM_CHECK_WITH_INFO(plan.mChunks.size() < maxChunks,
                "BounceTransferPlan: emitted chunks exceed maxChunks (%zu; maxChunkSizeBytes=%zu)", maxChunks,
                maxChunkSizeBytes);
            buildScatterRuns(current);
            plan.mChunks.emplace_back(std::move(current));
            current = BounceChunk{};
            cursor = 0;
        }
    };

    for (std::size_t i = 0; i < srcVec.size(); ++i)
    {
        auto const& src = srcVec[i];
        auto const& dst = dstVec[i];
        std::size_t const len = src.getLen();

        // A zero-length desc carries no data; skip it so it never forces an empty chunk.
        if (len == 0)
        {
            plan.mTotalDescs += 1;
            continue;
        }

        // Split descriptors larger than maxChunkSizeBytes into chunk-sized slices so callers with
        // arbitrarily large contiguous slabs still flow through the fixed-size staging arena.
        std::size_t offset = 0;
        while (offset < len)
        {
            std::size_t const remaining = len - offset;
            std::size_t const sliceLen = std::min(remaining, maxChunkSizeBytes);
            std::uint64_t const srcAddr = static_cast<std::uint64_t>(src.getAddr()) + offset;
            std::uint64_t const dstAddr = static_cast<std::uint64_t>(dst.getAddr()) + offset;

            bool const overflow = (cursor + sliceLen > maxChunkSizeBytes);
            bool const tooManyDescs = (current.srcPtrs.size() >= maxDescsPerChunk);

            // Extend the previous desc in place when src, dst AND the bounce cursor all advance
            // contiguously (the aligned cursor left no gap): one desc instead of two shrinks the
            // gather plan, the scatter runs and the wire messages. Only within the current chunk
            // (`!overflow`) and staying within the u32 per-desc size field.
            bool const srcDstContig = !current.srcPtrs.empty() && !overflow
                && srcAddr == current.srcPtrs.back() + current.sizes.back()
                && dstAddr == current.dstPtrs.back() + current.sizes.back()
                && cursor == current.bounceOffsets.back() + current.sizes.back()
                && static_cast<std::uint64_t>(current.sizes.back()) + sliceLen
                    <= std::numeric_limits<std::uint32_t>::max();
            if (srcDstContig)
            {
                current.sizes.back() += static_cast<std::uint32_t>(sliceLen);
                current.totalBytes += sliceLen;
                current.packedBytes = current.bounceOffsets.back() + current.sizes.back();
                cursor = alignUp(current.packedBytes, kAlignment);
                plan.mTotalBytes += sliceLen;
                offset += sliceLen;
                continue;
            }

            if (overflow || tooManyDescs)
            {
                flush();
                current.dstDeviceId = destinationDeviceId;
            }

            current.srcPtrs.push_back(srcAddr);
            current.dstPtrs.push_back(dstAddr);
            current.sizes.push_back(static_cast<std::uint32_t>(sliceLen));
            current.bounceOffsets.push_back(cursor);
            current.totalBytes += sliceLen;
            current.packedBytes = cursor + sliceLen; // extent to transfer (this desc is the furthest so far)
            cursor = alignUp(cursor + sliceLen, kAlignment);

            plan.mTotalBytes += sliceLen;
            offset += sliceLen;
        }
        plan.mTotalDescs += 1;
    }
    flush();

    return plan;
}

} // namespace tensorrt_llm::executor::kv_cache::bounce
