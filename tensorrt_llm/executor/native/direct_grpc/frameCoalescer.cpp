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

#include "direct_grpc/frameCoalescer.h"

#include "engine/v1/output.pb.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>

static_assert(std::endian::native == std::endian::little, "frameCoalescer requires little-endian host");

namespace tensorrt_llm::executor::direct_grpc
{

namespace pbv1 = ::trtllm::engine::v1;

namespace
{

constexpr uint32_t kNoExtraIndex = 0xFFFFFFFFU;
constexpr uint32_t kFrameExtrasField = 40U;
constexpr uint32_t kFrameAcksField = 50U;
constexpr uint32_t kServerMessageFrameField = 2U;
constexpr uint32_t kServerMessageSubmitAckField = 3U;
constexpr uint64_t kFrameHeaderOverheadBytes = 128U;
constexpr uint64_t kPerRowBaseWireBytes = 48U;

void appendVarint(std::string& out, uint64_t value)
{
    while (value >= 0x80U)
    {
        out.push_back(static_cast<char>((value & 0x7FU) | 0x80U));
        value >>= 7U;
    }
    out.push_back(static_cast<char>(value));
}

void appendLengthDelimited(std::string& out, uint32_t fieldNumber, std::string_view payload)
{
    appendVarint(out, (static_cast<uint64_t>(fieldNumber) << 3U) | 2U);
    appendVarint(out, payload.size());
    out.append(payload.data(), payload.size());
}

template <typename T>
std::string packColumn(std::vector<T> const& values)
{
    std::string out;
    if (!values.empty())
    {
        out.resize(values.size() * sizeof(T));
        std::memcpy(out.data(), values.data(), out.size());
    }
    return out;
}

struct RowWireTraits
{
    uint64_t fixedBytes = 0U;
    uint64_t numTokens = 0U;
    bool hasLogprobs = false;
    bool hasLpRank = false;
    bool hasLpTopk = false;
    bool hasCumLogprob = false;
};

RowWireTraits inspectRowWireTraits(EgressRow const& row) noexcept
{
    uint64_t const numTokens = static_cast<uint64_t>(row.frame.numTokens);
    bool const hasLogprobs = (row.sidecar != nullptr) && ((row.frame.rowFlags & kRowFlagHasLogprobs) != 0U)
        && !row.sidecar->lpSampled.empty();
    bool const hasLpRank = hasLogprobs && !row.sidecar->lpRank.empty();
    bool const hasLpTopk = hasLogprobs && !row.sidecar->lpTopkIds.empty();
    bool const hasCumLogprob = (row.sidecar != nullptr) && ((row.frame.rowFlags & kRowFlagHasCumLogprob) != 0U);

    uint64_t fixedBytes = kPerRowBaseWireBytes + numTokens * sizeof(int32_t) + row.rowExtra.size();
    if (hasLpTopk)
    {
        fixedBytes += static_cast<uint64_t>(row.sidecar->lpTopkIds.size()) * sizeof(int32_t);
        fixedBytes += static_cast<uint64_t>(row.sidecar->lpTopkLogprobs.size()) * sizeof(float);
    }
    return RowWireTraits{.fixedBytes = fixedBytes,
        .numTokens = numTokens,
        .hasLogprobs = hasLogprobs,
        .hasLpRank = hasLpRank,
        .hasLpTopk = hasLpTopk,
        .hasCumLogprob = hasCumLogprob};
}

uint64_t estimateFrameWideLogprobBytes(
    uint64_t nRows, uint64_t nTokens, bool anyLogprobs, bool anyLpRank, bool anyLpTopk, bool anyCumLp) noexcept
{
    uint64_t bytes = 0U;
    if (anyLogprobs && nTokens > 0U)
    {
        bytes += nTokens * sizeof(float);
        if (anyLpRank)
        {
            bytes += nTokens * sizeof(uint32_t);
        }
        if (anyLpTopk)
        {
            bytes += (nTokens + 1U) * sizeof(uint32_t);
        }
    }
    if (anyCumLp)
    {
        bytes += nRows * sizeof(double);
    }
    return bytes;
}

std::string serializeColumnarFrame(uint64_t frameSeq, uint64_t iterFirst, uint64_t iterLast, uint64_t emitTimeNs,
    std::vector<EgressRow> const& rows, std::vector<std::string> const& serializedAcks)
{
    size_t const nRows = rows.size();
    pbv1::Frame frame;
    frame.set_frame_seq(frameSeq);
    frame.set_iter_first(iterFirst);
    frame.set_iter_last(iterLast);
    frame.set_emit_time_ns(emitTimeNs);
    frame.set_n_rows(static_cast<uint32_t>(nRows));

    std::vector<uint64_t> handles(nRows);
    std::vector<uint32_t> seqs(nRows);
    std::vector<uint32_t> tokenOffsets(nRows + 1U, 0U);
    std::vector<int32_t> tokens;
    std::vector<uint8_t> finishes(nRows);
    std::vector<uint16_t> rowFlags(nRows);
    std::vector<int32_t> stopIndices(nRows, kNoStopIndex);
    std::vector<uint32_t> replaceFroms(nRows, kNoReplaceFrom);
    std::vector<double> cumLogprobs(nRows, std::numeric_limits<double>::quiet_NaN());
    std::vector<uint32_t> decodingIters(nRows, 0U);
    std::vector<uint32_t> cachedTokens(nRows, 0U);
    std::vector<uint32_t> extraIndices(nRows, kNoExtraIndex);
    std::vector<float> avgDecoded(nRows, std::numeric_limits<float>::quiet_NaN());

    bool anySeq = false;
    bool anyStop = false;
    bool anyReplace = false;
    bool anyCumLp = false;
    bool anyDecodingIter = false;
    bool anyCachedTokens = false;
    bool anyExtra = false;
    bool anyAvgDecoded = false;
    bool anyLogprobs = false;
    bool anyLpRank = false;
    bool anyLpTopk = false;

    size_t totalTokens = 0U;
    for (auto const& r : rows)
    {
        totalTokens += r.frame.numTokens;
    }
    tokens.reserve(totalTokens);

    std::vector<std::string_view> rawExtras;
    for (size_t i = 0U; i < nRows; ++i)
    {
        EgressRow const& r = rows[i];
        handles[i] = r.frame.handle;
        seqs[i] = r.frame.seq;
        anySeq = anySeq || (r.frame.seq != 0U);
        finishes[i] = r.frame.finishReason;
        uint16_t flags = r.frame.rowFlags;
        if (!r.rowExtra.empty())
        {
            flags = static_cast<uint16_t>(flags | kRowFlagHasExtra);
            extraIndices[i] = static_cast<uint32_t>(rawExtras.size());
            rawExtras.emplace_back(reinterpret_cast<char const*>(r.rowExtra.data()), r.rowExtra.size());
            anyExtra = true;
        }
        else
        {
            flags = static_cast<uint16_t>(flags & ~kRowFlagHasExtra);
        }
        if (r.sidecar == nullptr)
        {
            flags = static_cast<uint16_t>(flags & ~(kRowFlagHasLogprobs | kRowFlagHasCumLogprob));
        }
        else if ((flags & kRowFlagHasLogprobs) != 0U && r.sidecar->lpSampled.empty())
        {
            flags = static_cast<uint16_t>(flags & ~kRowFlagHasLogprobs);
        }
        rowFlags[i] = flags;
        stopIndices[i] = r.frame.stopIndex;
        anyStop = anyStop || (r.frame.stopIndex != kNoStopIndex);
        replaceFroms[i] = r.frame.replaceFrom;
        anyReplace = anyReplace || (r.frame.replaceFrom != kNoReplaceFrom);

        tokenOffsets[i] = static_cast<uint32_t>(tokens.size());
        if (r.frame.numTokens <= kInlineTokenCapacity)
        {
            tokens.insert(tokens.end(), r.frame.inlineTokens, r.frame.inlineTokens + r.frame.numTokens);
        }
        else if (r.overflowTokens != nullptr)
        {
            tokens.insert(tokens.end(), r.overflowTokens.get(), r.overflowTokens.get() + r.frame.numTokens);
        }
        decodingIters[i] = r.decodingIter;
        anyDecodingIter = anyDecodingIter || (r.decodingIter != 0U);
        cachedTokens[i] = r.cachedTokens;
        anyCachedTokens = anyCachedTokens || (r.cachedTokens != 0U);
        if (r.sidecar != nullptr)
        {
            RowSidecar const& sc = *r.sidecar;
            if ((flags & kRowFlagHasCumLogprob) != 0U)
            {
                cumLogprobs[i] = sc.cumLogprob;
                anyCumLp = true;
            }
            if (!std::isnan(sc.avgDecodedTokensPerIter))
            {
                avgDecoded[i] = sc.avgDecodedTokensPerIter;
                anyAvgDecoded = true;
            }
            if ((flags & kRowFlagHasLogprobs) != 0U)
            {
                anyLogprobs = true;
                anyLpRank = anyLpRank || !sc.lpRank.empty();
                anyLpTopk = anyLpTopk || !sc.lpTopkIds.empty();
            }
        }
    }
    tokenOffsets[nRows] = static_cast<uint32_t>(tokens.size());

    if (nRows > 0U)
    {
        frame.set_handle(packColumn(handles));
        if (anySeq)
        {
            frame.set_seq(packColumn(seqs));
        }
        frame.set_token_offsets(packColumn(tokenOffsets));
        if (!tokens.empty())
        {
            frame.set_tokens(packColumn(tokens));
        }
        frame.set_finish(packColumn(finishes));
        frame.set_row_flags(packColumn(rowFlags));
        if (anyStop)
        {
            frame.set_stop_index(packColumn(stopIndices));
        }
        if (anyReplace)
        {
            frame.set_replace_from(packColumn(replaceFroms));
        }
        if (anyCumLp)
        {
            frame.set_cum_logprob(packColumn(cumLogprobs));
        }
        if (anyDecodingIter)
        {
            frame.set_decoding_iter(packColumn(decodingIters));
        }
        if (anyCachedTokens)
        {
            frame.set_cached_tokens(packColumn(cachedTokens));
        }
        if (anyExtra)
        {
            frame.set_extra_index(packColumn(extraIndices));
        }
        if (anyAvgDecoded)
        {
            frame.set_avg_decoded_tokens_per_iter(packColumn(avgDecoded));
        }
        if (anyLogprobs && !tokens.empty())
        {
            std::vector<float> lpSampled(tokens.size(), std::numeric_limits<float>::quiet_NaN());
            std::vector<uint32_t> lpRank(anyLpRank ? tokens.size() : 0U, 0U);
            std::vector<uint32_t> lpTopkOffsets(anyLpTopk ? tokens.size() + 1U : 0U, 0U);
            std::vector<int32_t> lpTopkIds;
            std::vector<float> lpTopkLogprobs;
            size_t tokCursor = 0U;
            for (size_t i = 0U; i < nRows; ++i)
            {
                EgressRow const& r = rows[i];
                size_t const nt = static_cast<size_t>(tokenOffsets[i + 1U] - tokenOffsets[i]);
                bool const rowHasLp = (rowFlags[i] & kRowFlagHasLogprobs) != 0U && r.sidecar != nullptr;
                for (size_t j = 0U; j < nt; ++j)
                {
                    if (rowHasLp && j < r.sidecar->lpSampled.size())
                    {
                        lpSampled[tokCursor + j] = r.sidecar->lpSampled[j];
                    }
                    if (anyLpRank && rowHasLp && j < r.sidecar->lpRank.size())
                    {
                        lpRank[tokCursor + j] = r.sidecar->lpRank[j];
                    }
                    if (anyLpTopk)
                    {
                        lpTopkOffsets[tokCursor + j] = static_cast<uint32_t>(lpTopkIds.size());
                        if (rowHasLp && j + 1U < r.sidecar->lpTopkOffsets.size())
                        {
                            uint32_t const c0 = r.sidecar->lpTopkOffsets[j];
                            uint32_t const c1 = r.sidecar->lpTopkOffsets[j + 1U];
                            if (c0 <= c1 && c1 <= r.sidecar->lpTopkIds.size() && c1 <= r.sidecar->lpTopkLogprobs.size())
                            {
                                lpTopkIds.insert(lpTopkIds.end(), r.sidecar->lpTopkIds.begin() + c0,
                                    r.sidecar->lpTopkIds.begin() + c1);
                                lpTopkLogprobs.insert(lpTopkLogprobs.end(), r.sidecar->lpTopkLogprobs.begin() + c0,
                                    r.sidecar->lpTopkLogprobs.begin() + c1);
                            }
                        }
                    }
                }
                tokCursor += nt;
            }
            if (anyLpTopk)
            {
                lpTopkOffsets[tokens.size()] = static_cast<uint32_t>(lpTopkIds.size());
                frame.set_lp_topk_offsets(packColumn(lpTopkOffsets));
                frame.set_lp_topk_ids(packColumn(lpTopkIds));
                frame.set_lp_topk_logprobs(packColumn(lpTopkLogprobs));
            }
            frame.set_lp_sampled(packColumn(lpSampled));
            if (anyLpRank)
            {
                frame.set_lp_rank(packColumn(lpRank));
            }
        }
    }

    std::string frameBytes;
    frame.SerializeToString(&frameBytes);
    for (std::string_view const extra : rawExtras)
    {
        appendLengthDelimited(frameBytes, kFrameExtrasField, extra);
    }
    for (std::string const& ack : serializedAcks)
    {
        appendLengthDelimited(frameBytes, kFrameAcksField, ack);
    }
    std::string serverMsgBytes;
    serverMsgBytes.reserve(frameBytes.size() + 16U);
    appendLengthDelimited(serverMsgBytes, kServerMessageFrameField, frameBytes);
    return serverMsgBytes;
}

} // namespace

FrameCoalescer::FrameCoalescer(CoalescerConfig config)
    : mConfig(config)
{
    if (mConfig.maxRowsPerFrame == 0U)
    {
        mConfig.maxRowsPerFrame = 1U;
    }
    if (mConfig.maxFrameBytes < 1024U)
    {
        mConfig.maxFrameBytes = 1024U;
    }
}

void FrameCoalescer::enqueueSerializedAck(std::string serializedAck)
{
    mPendingAckBytes += static_cast<uint64_t>(serializedAck.size()) + 8U;
    mPendingAcks.push_back(std::move(serializedAck));
}

void FrameCoalescer::enqueueAck(pbv1::SubmitAck const& ack)
{
    std::string bytes;
    ack.SerializeToString(&bytes);
    enqueueSerializedAck(std::move(bytes));
}

void FrameCoalescer::recordDoneHandle(uint64_t handle)
{
    mFinalizedSeqsByHandle.erase(handle);
    if (mDoneHandles.insert(handle).second)
    {
        mDoneHandleOrder.push_back(handle);
        while (mDoneHandleOrder.size() > kMaxRetainedDoneHandles)
        {
            mDoneHandles.erase(mDoneHandleOrder.front());
            mDoneHandleOrder.pop_front();
        }
    }
}

bool FrameCoalescer::isSeqFinalized(uint64_t handle, uint32_t seq) const noexcept
{
    auto const it = mFinalizedSeqsByHandle.find(handle);
    if (it == mFinalizedSeqsByHandle.end())
    {
        return false;
    }
    return std::find(it->second.begin(), it->second.end(), seq) != it->second.end();
}

uint64_t FrameCoalescer::expandStepSeq(uint32_t stepSeq32) noexcept
{
    if (!mHasStepSeq)
    {
        mHasStepSeq = true;
        mLastStepSeq32 = stepSeq32;
        return static_cast<uint64_t>(stepSeq32);
    }
    constexpr uint32_t kHalfRange = uint32_t{1U} << 31U;
    if (stepSeq32 < mLastStepSeq32 && (mLastStepSeq32 - stepSeq32) > kHalfRange)
    {
        mIterEpoch += (uint64_t{1U} << 32U);
    }
    mLastStepSeq32 = stepSeq32;
    return mIterEpoch + static_cast<uint64_t>(stepSeq32);
}

void FrameCoalescer::trackStallAnchor(bool active, std::chrono::steady_clock::time_point now) noexcept
{
    if (!active)
    {
        mStallTimerActive = false;
        return;
    }
    if (!mStallTimerActive)
    {
        mStallTimerActive = true;
        mStallAnchor = now;
    }
}

bool FrameCoalescer::isBacklogged(SessionStats const& st) const noexcept
{
    return st.pendingCount > 0U || !mBufferedRows.empty() || !mPendingAcks.empty()
        || mUnackedWireBytes > mConfig.mergeUnconsumedBytes;
}

uint64_t FrameCoalescer::onProgress(
    uint64_t consumedFrameSeq, SessionOutbox& outbox, std::chrono::steady_clock::time_point now)
{
    if (consumedFrameSeq <= mConsumedFrameSeq)
    {
        return 0U;
    }
    mConsumedFrameSeq = std::min(consumedFrameSeq, mEmittedFrameSeq);
    uint64_t ackedAccounted = 0U;
    while (!mUnackedFrames.empty() && mUnackedFrames.front().frameSeq <= mConsumedFrameSeq)
    {
        PendingFrameAck const& front = mUnackedFrames.front();
        ackedAccounted += front.accountedBytes;
        mUnackedAccountedBytes
            = (mUnackedAccountedBytes >= front.accountedBytes) ? (mUnackedAccountedBytes - front.accountedBytes) : 0U;
        mUnackedWireBytes = (mUnackedWireBytes >= front.wireBytes) ? (mUnackedWireBytes - front.wireBytes) : 0U;
        mUnackedFrames.pop_front();
    }
    if (ackedAccounted > 0U)
    {
        (void) outbox.ackBytes(ackedAccounted);
    }
    if (mEmittedFrameSeq > mConsumedFrameSeq && isBacklogged(outbox.stats()))
    {
        mStallTimerActive = true;
        mStallAnchor = now;
    }
    else
    {
        mStallTimerActive = false;
    }
    return ackedAccounted;
}

BackpressureLevel FrameCoalescer::backpressureLevel(SessionOutbox const& outbox) const noexcept
{
    SessionStats const st = outbox.stats();
    uint64_t const totalPending = st.pendingBytes + mPendingAckBytes;
    if (st.slowConsumerTripped || totalPending >= mConfig.hardUnconsumedBytes)
    {
        return BackpressureLevel::kHardSlowConsumer;
    }
    if (totalPending >= mConfig.softUnconsumedBytes)
    {
        return BackpressureLevel::kSoftOverloaded;
    }
    return BackpressureLevel::kNormal;
}

bool FrameCoalescer::isStalled(SessionOutbox const& outbox, std::chrono::steady_clock::time_point now) const noexcept
{
    if (mConfig.stallTimeoutMs == 0U || !mStallTimerActive || mEmittedFrameSeq <= mConsumedFrameSeq
        || !isBacklogged(outbox.stats()))
    {
        return false;
    }
    auto const elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - mStallAnchor).count();
    return elapsedMs >= static_cast<int64_t>(mConfig.stallTimeoutMs);
}

size_t FrameCoalescer::drainOutboxRows(SessionOutbox& outbox)
{
    std::vector<EgressRow> drained;
    size_t const count = outbox.drainFrames(drained, std::numeric_limits<size_t>::max());
    for (EgressRow& row : drained)
    {
        mBufferedRows.push_back(std::move(row));
    }
    return count;
}

void FrameCoalescer::drainOutboxIntoBuffer(SessionOutbox& outbox)
{
    (void) drainOutboxRows(outbox);
    trackStallAnchor(
        mEmittedFrameSeq > mConsumedFrameSeq && isBacklogged(outbox.stats()), std::chrono::steady_clock::now());
}

CoalescedMessage FrameCoalescer::buildNextMessage(SessionOutbox& outbox, std::chrono::steady_clock::time_point now)
{
    CoalescedMessage result{};
    SessionStats const st = outbox.stats();
    if (st.slowConsumerTripped || (st.pendingBytes + mPendingAckBytes) >= mConfig.hardUnconsumedBytes)
    {
        result.status = CoalesceStatus::kSlowConsumerHard;
        result.errorDetails = "slow consumer backpressure: unconsumed bytes reached hard limit";
        return result;
    }
    if (isStalled(outbox, now))
    {
        result.status = CoalesceStatus::kSlowConsumerStall;
        result.errorDetails = "slow consumer stall timeout: consumed_frame_seq did not advance";
        return result;
    }

    (void) drainOutboxRows(outbox);

    auto popFrontAck = [&]() -> std::string
    {
        std::string ackBytes = std::move(mPendingAcks.front());
        mPendingAcks.pop_front();
        uint64_t const entryBytes = static_cast<uint64_t>(ackBytes.size()) + 8U;
        mPendingAckBytes = (mPendingAckBytes >= entryBytes) ? (mPendingAckBytes - entryBytes) : 0U;
        return ackBytes;
    };

    auto emitStandaloneAck = [&]() -> CoalescedMessage
    {
        std::string const ackBytes = popFrontAck();
        result.status = CoalesceStatus::kMessageReady;
        result.isFrame = false;
        result.wireBytes.reserve(ackBytes.size() + 16U);
        appendLengthDelimited(result.wireBytes, kServerMessageSubmitAckField, ackBytes);
        trackStallAnchor(mEmittedFrameSeq > mConsumedFrameSeq && isBacklogged(outbox.stats()), now);
        return result;
    };

    // Preserve common.proto SubmitAck-before-rows ordering without exceeding maxFrameBytes:
    // if queued acks alone cannot fit alongside rows within half of maxFrameBytes, flush
    // the oldest SubmitAck standalone before packing any output rows.
    uint64_t const maxAckPiggybackBudget = (mConfig.maxFrameBytes > kFrameHeaderOverheadBytes)
        ? ((mConfig.maxFrameBytes - kFrameHeaderOverheadBytes) / 2U)
        : 0U;
    if (!mPendingAcks.empty() && mPendingAckBytes > maxAckPiggybackBudget)
    {
        return emitStandaloneAck();
    }

    std::vector<EgressRow> batchRows;
    batchRows.reserve(mConfig.maxRowsPerFrame);
    // Reserve space for ALL queued acks up front so every pending SubmitAck piggybacks on
    // this Frame without overflowing maxFrameBytes or allowing rows to overtake their ack.
    uint64_t baseEstBytes = kFrameHeaderOverheadBytes + mPendingAckBytes;
    uint64_t batchTokens = 0U;
    bool batchAnyLogprobs = false;
    bool batchAnyLpRank = false;
    bool batchAnyLpTopk = false;
    bool batchAnyCumLp = false;
    uint64_t totalAccounted = 0U;
    uint64_t iterFirst = std::numeric_limits<uint64_t>::max();
    uint64_t iterLast = 0U;

    while (batchRows.size() < mConfig.maxRowsPerFrame)
    {
        if (mBufferedRows.empty() && drainOutboxRows(outbox) == 0U)
        {
            break;
        }
        EgressRow const& next = mBufferedRows.front();
        if (mDoneHandles.find(next.frame.handle) != mDoneHandles.end()
            || isSeqFinalized(next.frame.handle, next.frame.seq))
        {
            uint64_t const dropBytes = next.accountedBytes;
            mBufferedRows.pop_front();
            ++mDroppedDuplicateSeqFinal;
            (void) outbox.ackBytes(dropBytes);
            continue;
        }
        RowWireTraits const traits = inspectRowWireTraits(next);
        uint64_t const nextBaseBytes = baseEstBytes + traits.fixedBytes;
        uint64_t const nextRows = static_cast<uint64_t>(batchRows.size()) + 1U;
        uint64_t const nextTokens = batchTokens + traits.numTokens;
        bool const nextAnyLogprobs = batchAnyLogprobs || traits.hasLogprobs;
        bool const nextAnyLpRank = batchAnyLpRank || traits.hasLpRank;
        bool const nextAnyLpTopk = batchAnyLpTopk || traits.hasLpTopk;
        bool const nextAnyCumLp = batchAnyCumLp || traits.hasCumLogprob;
        uint64_t const nextTotalEst = nextBaseBytes
            + estimateFrameWideLogprobBytes(
                nextRows, nextTokens, nextAnyLogprobs, nextAnyLpRank, nextAnyLpTopk, nextAnyCumLp);
        if (nextTotalEst > mConfig.maxFrameBytes)
        {
            if (!batchRows.empty() || !mPendingAcks.empty())
            {
                break;
            }
        }
        EgressRow row = std::move(mBufferedRows.front());
        mBufferedRows.pop_front();
        bool const isReqDone = (row.frame.rowFlags & kRowFlagRequestDone) != 0U;
        if (isReqDone)
        {
            recordDoneHandle(row.frame.handle);
            result.doneHandles.push_back(row.frame.handle);
        }
        else if ((row.frame.rowFlags & kRowFlagSeqFinal) != 0U)
        {
            mFinalizedSeqsByHandle[row.frame.handle].push_back(row.frame.seq);
        }
        uint64_t const step64 = expandStepSeq(row.frame.stepSeq);
        iterFirst = std::min(iterFirst, step64);
        iterLast = std::max(iterLast, step64);
        baseEstBytes = nextBaseBytes;
        batchTokens = nextTokens;
        batchAnyLogprobs = nextAnyLogprobs;
        batchAnyLpRank = nextAnyLpRank;
        batchAnyLpTopk = nextAnyLpTopk;
        batchAnyCumLp = nextAnyCumLp;
        totalAccounted += row.accountedBytes;
        batchRows.push_back(std::move(row));
    }

    if (batchRows.empty())
    {
        if (mPendingAcks.empty())
        {
            trackStallAnchor(mEmittedFrameSeq > mConsumedFrameSeq && isBacklogged(outbox.stats()), now);
            return result;
        }
        return emitStandaloneAck();
    }

    std::vector<std::string> piggybackAcks;
    piggybackAcks.reserve(mPendingAcks.size());
    while (!mPendingAcks.empty())
    {
        piggybackAcks.push_back(popFrontAck());
    }

    uint64_t const frameSeq = mNextFrameSeq++;
    uint64_t const emitTimeNs
        = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
    result.wireBytes = serializeColumnarFrame(frameSeq, iterFirst, iterLast, emitTimeNs, batchRows, piggybackAcks);
    result.status = CoalesceStatus::kMessageReady;
    result.isFrame = true;
    result.frameSeq = frameSeq;
    result.rowCount = static_cast<uint32_t>(batchRows.size());
    result.accountedBytes = totalAccounted;

    mEmittedFrameSeq = frameSeq;
    mUnackedAccountedBytes += totalAccounted;
    mUnackedWireBytes += result.wireBytes.size();
    mUnackedFrames.push_back(PendingFrameAck{.frameSeq = frameSeq,
        .accountedBytes = totalAccounted,
        .wireBytes = result.wireBytes.size(),
        .doneHandles = result.doneHandles});

    trackStallAnchor(isBacklogged(outbox.stats()), now);
    return result;
}

bool FrameCoalescer::hasPendingWork(SessionOutbox const& outbox) const noexcept
{
    return !mBufferedRows.empty() || !mPendingAcks.empty() || outbox.stats().pendingCount > 0U;
}

std::vector<uint64_t> FrameCoalescer::collectUndeliveredDoneHandles(SessionOutbox* outbox)
{
    if (outbox != nullptr)
    {
        (void) drainOutboxRows(*outbox);
    }
    std::vector<uint64_t> undelivered;
    HandleSet seen;
    auto addUnique = [&](uint64_t h)
    {
        if (seen.insert(h).second)
        {
            undelivered.push_back(h);
        }
    };
    for (auto const& pf : mUnackedFrames)
    {
        for (uint64_t const h : pf.doneHandles)
        {
            addUnique(h);
        }
    }
    for (auto const& row : mBufferedRows)
    {
        if ((row.frame.rowFlags & kRowFlagRequestDone) != 0U)
        {
            addUnique(row.frame.handle);
        }
    }
    return undelivered;
}

CoalescerStats FrameCoalescer::stats(SessionOutbox const& outbox) const noexcept
{
    return CoalescerStats{.emittedFrameSeq = mEmittedFrameSeq,
        .consumedFrameSeq = mConsumedFrameSeq,
        .unackedAccountedBytes = mUnackedAccountedBytes,
        .unackedWireBytes = mUnackedWireBytes,
        .bufferedRows = mBufferedRows.size(),
        .pendingAcks = mPendingAcks.size(),
        .droppedDuplicateSeqFinal = mDroppedDuplicateSeqFinal,
        .backpressure = backpressureLevel(outbox)};
}

} // namespace tensorrt_llm::executor::direct_grpc
