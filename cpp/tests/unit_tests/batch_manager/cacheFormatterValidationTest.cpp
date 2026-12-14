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

#include "tensorrt_llm/batch_manager/cacheFormatter.h"
#include "tensorrt_llm/batch_manager/cacheTransBuffer.h"
#include "tensorrt_llm/batch_manager/cacheTransferLayer.h"
#include "tensorrt_llm/batch_manager/dataTransceiver.h"
#include "tensorrt_llm/batch_manager/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/llmRequest.h"
#include "tensorrt_llm/batch_manager/mlaCacheFormatter.h"
#include "tensorrt_llm/executor/cacheCommunicator.h"
#include "tensorrt_llm/executor/dataTransceiverState.h"
#include "tensorrt_llm/runtime/cudaStream.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace tbm = tensorrt_llm::batch_manager;
namespace tkv = tensorrt_llm::batch_manager::kv_cache_manager;
namespace texec = tensorrt_llm::executor;

using texec::kv_cache::CacheState;
using texec::kv_cache::CommState;
using texec::kv_cache::Connection;
using texec::kv_cache::ConnectionManager;
using texec::kv_cache::DataContext;
using tensorrt_llm::runtime::SizeType32;

namespace
{

CacheState makeMlaCacheState(SizeType32 tp, SizeType32 pp, SizeType32 cp, bool enableAttentionDP, int dpRank,
    int dpSize, tensorrt_llm::DataType dataType = tensorrt_llm::DataType::kHALF)
{
    return CacheState{std::vector<SizeType32>{1}, /*sizePerHead=*/64, /*tokensPerBlock=*/16, tp, pp, cp,
        std::vector<SizeType32>{1}, dataType, CacheState::AttentionType::kMLA, /*kvFactor=*/2, enableAttentionDP,
        dpRank, dpSize};
}

CacheState makeDefaultCacheState(
    SizeType32 tp, SizeType32 pp, SizeType32 cp, bool enableAttentionDP, int dpRank, int dpSize)
{
    return CacheState{std::vector<SizeType32>{4}, /*sizePerHead=*/64, /*tokensPerBlock=*/16, tp, pp, cp,
        std::vector<SizeType32>{1}, tensorrt_llm::DataType::kHALF, CacheState::AttentionType::kDEFAULT, /*kvFactor=*/2,
        enableAttentionDP, dpRank, dpSize};
}

std::string serializeRequestInfo(uint64_t requestId, CacheState const& state, bool arbitrary)
{
    texec::DataTransceiverState transState{state, CommState{static_cast<std::uint16_t>(0), "127.0.0.1"}};
    tbm::RequestInfo reqInfo(requestId, transState);
    reqInfo.setIsArbitraryTransfer(arbitrary);
    std::ostringstream oss;
    tbm::RequestInfo::serialize(reqInfo, oss);
    return oss.str();
}

std::unique_ptr<tkv::KVCacheManager> makeSmallKvCacheManager(SizeType32 numHeads)
{
    auto const stream = std::make_shared<tensorrt_llm::runtime::CudaStream>();
    using BlocksPerWindow = std::map<SizeType32, std::tuple<SizeType32, SizeType32>>;
    auto const blocksPerWindow = BlocksPerWindow{{64, {8, 0}}};
    auto manager = std::make_unique<tkv::KVCacheManager>(/*numLayers=*/1, numHeads, /*sizePerHead=*/64,
        /*tokensPerBlock=*/16, blocksPerWindow, /*maxNumSequences=*/2, /*maxBeamWidth=*/1, std::vector<SizeType32>{64},
        tensorrt_llm::DataType::kHALF, /*sinkTokenLength=*/0, stream,
        /*maxSequenceLength=*/64, /*chunkSize=*/64, /*enableBlockReuse=*/true, tkv::CacheType::kSELF, std::nullopt,
        nullptr, /*enablePartialReuse=*/false);
    manager->allocatePools(false);
    return manager;
}

struct EventLog
{
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<uint64_t> consumedIds;
    std::vector<std::pair<uint64_t, bool>> readySignals;

    void recordConsumed(uint64_t requestId)
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            consumedIds.push_back(requestId);
        }
        cv.notify_all();
    }

    void recordReady(uint64_t requestId, bool isReady)
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            readySignals.emplace_back(requestId, isReady);
        }
        cv.notify_all();
    }

    bool waitForConsumed(uint64_t requestId, std::chrono::milliseconds timeout)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout,
            [&]() { return std::find(consumedIds.begin(), consumedIds.end(), requestId) != consumedIds.end(); });
    }

    bool waitForReady(uint64_t requestId, std::chrono::milliseconds timeout)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout,
            [&]()
            {
                return std::any_of(readySignals.begin(), readySignals.end(),
                    [requestId](auto const& entry) { return entry.first == requestId; });
            });
    }
};

class ScriptedConnection final : public Connection
{
public:
    ScriptedConnection(uint64_t requestId, std::string serializedInfo, EventLog& events)
        : mRequestId(requestId)
        , mSerializedInfo(std::move(serializedInfo))
        , mEvents(events)
    {
    }

    void send(DataContext const& ctx, void const* data, size_t size) const override
    {
        if (ctx.getTag() == tbm::TransceiverTag::kREADY_SIGNAL_TAG && size == sizeof(bool))
        {
            bool isReady = false;
            std::memcpy(&isReady, data, sizeof(bool));
            mEvents.recordReady(mRequestId, isReady);
        }
    }

    void recv(DataContext const& ctx, void* data, size_t size) const override
    {
        if (ctx.getTag() == tbm::TransceiverTag::kINFO_SIZE_TAG)
        {
            ASSERT_EQ(size, sizeof(std::uint64_t));
            std::uint64_t const infoSize = mSerializedInfo.size();
            std::memcpy(data, &infoSize, sizeof(infoSize));
        }
        else if (ctx.getTag() == tbm::TransceiverTag::kINFO_TAG)
        {
            ASSERT_EQ(size, mSerializedInfo.size());
            std::memcpy(data, mSerializedInfo.data(), size);
            mEvents.recordConsumed(mRequestId);
        }
    }

private:
    uint64_t mRequestId;
    std::string mSerializedInfo;
    EventLog& mEvents;
};

class ScriptedConnectionManager final : public ConnectionManager
{
public:
    ScriptedConnectionManager()
        : mCommState(static_cast<std::uint16_t>(0), "127.0.0.1")
    {
    }

    void pushSerializedRequest(uint64_t requestId, std::string payload)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mQueue.push_back(std::make_unique<ScriptedConnection>(requestId, std::move(payload), mEvents));
        mCv.notify_one();
    }

    void stop()
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mRunning = false;
        mCv.notify_all();
    }

    EventLog& events() noexcept
    {
        return mEvents;
    }

    Connection const* recvConnect(DataContext const& ctx, void* data, size_t size) override
    {
        std::unique_lock<std::mutex> lock(mMutex);
        while (mQueue.empty() && mRunning && !ctx.getTransferTerminate().load())
        {
            mCv.wait_for(lock, std::chrono::milliseconds(20));
        }
        if (mQueue.empty() || !mRunning || ctx.getTransferTerminate().load())
        {
            return nullptr;
        }
        auto conn = std::move(mQueue.front());
        mQueue.pop_front();
        Connection const* raw = conn.get();
        mDelivered.push_back(std::move(conn));
        if (size == sizeof(tbm::TransceiverTag::Id))
        {
            auto const reqId = tbm::TransceiverTag::Id::REQUEST_SEND;
            std::memcpy(data, &reqId, sizeof(reqId));
        }
        return raw;
    }

    [[nodiscard]] std::vector<Connection const*> getConnections(CommState const&) override
    {
        return {};
    }

    [[nodiscard]] CommState const& getCommState() const override
    {
        return mCommState;
    }

    [[nodiscard]] bool isRunning() const override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        return mRunning;
    }

private:
    CommState mCommState;
    mutable std::mutex mMutex;
    std::condition_variable mCv;
    std::deque<std::unique_ptr<ScriptedConnection>> mQueue;
    std::vector<std::unique_ptr<ScriptedConnection>> mDelivered;
    bool mRunning{true};
    EventLog mEvents;
};

} // namespace

TEST(CacheFormatterValidationTest, MlaFormatterRejectsInvalidParallelConfig)
{
    auto manager = makeSmallKvCacheManager(/*numHeads=*/1);
    auto transBuffer = std::make_unique<tkv::CacheTransBufferManager>(manager.get(), std::nullopt);
    tkv::MLACacheFormatter formatter(manager.get(), {transBuffer.get()});

    auto const validSelf = makeMlaCacheState(2, 1, 1, true, 0, 2);
    auto const validDest = makeMlaCacheState(2, 1, 1, true, 1, 2);
    auto const validDpOff = makeMlaCacheState(2, 1, 1, false, 0, 0);

    EXPECT_TRUE(formatter.inquireSupport(validSelf, validDest));
    EXPECT_TRUE(formatter.inquireSupport(validDpOff, validDpOff));
    EXPECT_TRUE(tkv::MLACacheFormatter::needSendCache(validSelf, validDest, 0));
    EXPECT_TRUE(tkv::MLACacheFormatter::needSendCache(validDpOff, validDpOff, 0));

    auto const dpZero = makeMlaCacheState(2, 1, 1, true, 0, 0);
    auto const dpNegative = makeMlaCacheState(2, 1, 1, true, 0, -1);
    auto const tpIntMin = makeMlaCacheState(std::numeric_limits<SizeType32>::min(), 1, 1, true, 0, -1);
    auto const dpGreaterThanTp = makeMlaCacheState(2, 1, 1, true, 0, 4);
    auto const dpNotDividingTp = makeMlaCacheState(4, 1, 1, true, 0, 3);
    auto const dpRankOutOfRange = makeMlaCacheState(2, 1, 1, true, 2, 2);
    auto const tpZero = makeMlaCacheState(0, 1, 1, false, 0, 0);
    auto const cpZero = makeMlaCacheState(2, 1, 0, false, 0, 0);
    auto const tpCpOverflow = makeMlaCacheState(65536, 1, 65536, false, 0, 0);

    for (auto const& invalidState : {dpZero, dpNegative, tpIntMin, dpGreaterThanTp, dpNotDividingTp, dpRankOutOfRange,
             tpZero, cpZero, tpCpOverflow})
    {
        auto const& par = invalidState.getParallelConfig();
        SCOPED_TRACE(testing::Message() << "TP=" << par.mTensorParallelism << " PP=" << par.mPipelineParallelism
                                        << " CP=" << par.mContextParallelism << " DP=" << par.mEnableAttentionDP
                                        << " DPrank=" << par.mDPrank << " DPsize=" << par.mDPsize);
        EXPECT_FALSE(formatter.inquireSupport(validSelf, invalidState));
        EXPECT_FALSE(formatter.inquireSupport(invalidState, validDest));
        EXPECT_THROW((void) tkv::MLACacheFormatter::needSendCache(validSelf, invalidState, 0), std::exception);
        EXPECT_THROW((void) tkv::MLACacheFormatter::needSendCache(invalidState, validDest, 0), std::exception);
    }

    EXPECT_THROW((void) tkv::MLACacheFormatter::needSendCache(validSelf, validDest, -1), std::exception);
}

TEST(CacheFormatterValidationTest, DefaultFormatterRejectsInvalidParallelConfig)
{
    auto manager = makeSmallKvCacheManager(/*numHeads=*/4);
    auto transBuffer = std::make_unique<tkv::CacheTransBufferManager>(manager.get(), std::nullopt);
    tkv::CacheFormatter formatter(manager.get(), transBuffer.get());

    auto const validSelf = makeDefaultCacheState(2, 1, 1, true, 0, 2);
    auto const validDest = makeDefaultCacheState(2, 1, 1, true, 1, 2);
    auto const validDpOff = makeDefaultCacheState(2, 1, 1, false, 0, 0);

    EXPECT_TRUE(formatter.inquireSupport(validSelf, validDest));
    EXPECT_TRUE(formatter.inquireSupport(validDpOff, validDpOff));

    auto const dpZero = makeDefaultCacheState(2, 1, 1, true, 0, 0);
    auto const dpNegative = makeDefaultCacheState(2, 1, 1, true, 0, -1);
    auto const dpGreaterThanTp = makeDefaultCacheState(2, 1, 1, true, 0, 4);
    auto const tpZero = makeDefaultCacheState(0, 1, 1, false, 0, 0);

    for (auto const& invalidState : {dpZero, dpNegative, dpGreaterThanTp, tpZero})
    {
        auto const& par = invalidState.getParallelConfig();
        SCOPED_TRACE(testing::Message() << "TP=" << par.mTensorParallelism << " PP=" << par.mPipelineParallelism
                                        << " CP=" << par.mContextParallelism << " DP=" << par.mEnableAttentionDP
                                        << " DPrank=" << par.mDPrank << " DPsize=" << par.mDPsize);
        EXPECT_FALSE(formatter.inquireSupport(validSelf, invalidState));
        EXPECT_FALSE(formatter.inquireSupport(invalidState, validDest));
    }
}

TEST(CacheFormatterValidationTest, CacheSenderRecoversAfterInvalidPeerRequestInfo)
{
    auto manager = makeSmallKvCacheManager(/*numHeads=*/1);
    auto transBuffer = std::make_unique<tkv::CacheTransBufferManager>(manager.get(), std::nullopt);
    auto const selfState = makeMlaCacheState(1, 1, 1, true, 0, 1);

    tbm::CacheTransferLayer transferLayer(
        selfState, std::make_unique<tkv::MLACacheFormatter>(manager.get(), std::vector{transBuffer.get()}));

    ScriptedConnectionManager connManager;
    tbm::CacheSender sender(&connManager, /*selfIndex=*/0, std::move(transferLayer));

    auto inputTokens = std::make_shared<std::vector<tensorrt_llm::runtime::TokenIdType>>(16, 1);
    tensorrt_llm::executor::SamplingConfig samplingConfig{1};
    auto registeredRequest = std::make_shared<tbm::LlmRequest>(
        /*requestId=*/100, /*maxNewTokens=*/1, inputTokens, samplingConfig, /*isStreaming=*/false);
    auto registeredFuture = sender.sendAsync(registeredRequest);

    auto const invalidPeerState = makeMlaCacheState(1, 1, 1, true, 0, 0);
    connManager.pushSerializedRequest(100, serializeRequestInfo(100, invalidPeerState, true));
    ASSERT_TRUE(connManager.events().waitForConsumed(100, std::chrono::seconds(5)));
    EXPECT_EQ(registeredFuture.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);

    connManager.pushSerializedRequest(102, std::string(12, '\0'));
    ASSERT_TRUE(connManager.events().waitForConsumed(102, std::chrono::seconds(5)));

    auto const validPeerState = makeMlaCacheState(1, 1, 1, true, 0, 1);
    connManager.pushSerializedRequest(101, serializeRequestInfo(101, validPeerState, true));
    ASSERT_TRUE(connManager.events().waitForReady(101, std::chrono::seconds(5)));
    EXPECT_EQ(registeredFuture.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);

    {
        std::lock_guard<std::mutex> lock(connManager.events().mutex);
        EXPECT_EQ(connManager.events().consumedIds, (std::vector<uint64_t>{100, 102, 101}));
        EXPECT_EQ(connManager.events().readySignals, (std::vector<std::pair<uint64_t, bool>>{{101, false}}));
    }
    connManager.stop();
}

TEST(CacheFormatterValidationTest, CacheSenderPropagatesCompatibilityFailureForRegisteredRequest)
{
    auto manager = makeSmallKvCacheManager(/*numHeads=*/1);
    auto transBuffer = std::make_unique<tkv::CacheTransBufferManager>(manager.get(), std::nullopt);
    auto const selfState = makeMlaCacheState(1, 1, 1, true, 0, 1, tensorrt_llm::DataType::kHALF);

    tbm::CacheTransferLayer transferLayer(
        selfState, std::make_unique<tkv::MLACacheFormatter>(manager.get(), std::vector{transBuffer.get()}));

    ScriptedConnectionManager connManager;
    tbm::CacheSender sender(&connManager, /*selfIndex=*/0, std::move(transferLayer));

    auto inputTokens = std::make_shared<std::vector<tensorrt_llm::runtime::TokenIdType>>(16, 1);
    tensorrt_llm::executor::SamplingConfig samplingConfig{1};
    auto llmRequest = std::make_shared<tbm::LlmRequest>(
        /*requestId=*/300, /*maxNewTokens=*/1, inputTokens, samplingConfig, /*isStreaming=*/false);
    auto sendFuture = sender.sendAsync(llmRequest);

    auto const mismatchedPeerState = makeMlaCacheState(1, 1, 1, true, 0, 1, tensorrt_llm::DataType::kFLOAT);
    connManager.pushSerializedRequest(300, serializeRequestInfo(300, mismatchedPeerState, false));

    ASSERT_EQ(sendFuture.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    try
    {
        sendFuture.get();
        FAIL() << "Expected compatibility exception";
    }
    catch (std::exception const& err)
    {
        EXPECT_NE(std::string(err.what()).find("does not currently support these cacheState"), std::string::npos)
            << err.what();
    }
    connManager.stop();
}
