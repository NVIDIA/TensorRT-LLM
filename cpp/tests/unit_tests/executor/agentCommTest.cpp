/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/common/tllmDataType.h"
#include "tensorrt_llm/executor/cache_transmission/agent_utils/connection.h"
#include <chrono>
#include <gtest/gtest.h>
#include <optional>
#include <sstream>
#include <thread>

using namespace tensorrt_llm::batch_manager::kv_cache_manager;
using namespace tensorrt_llm::runtime;
using namespace tensorrt_llm::executor::kv_cache;

namespace
{

template <typename Fn>
auto runWithBoundedTerminate(int timeoutMs, Fn&& fn)
{
    std::atomic<bool> terminateFlag{false};
    std::atomic<bool> finished{false};
    std::thread watchdog(
        [&]()
        {
            for (int elapsed = 0; elapsed < timeoutMs && !finished.load(); elapsed += 25)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            if (!finished.load())
            {
                terminateFlag.store(true);
            }
        });
    auto cleanup = [&]()
    {
        finished.store(true);
        watchdog.join();
    };
    try
    {
        auto result = fn(terminateFlag);
        cleanup();
        return std::make_pair(std::move(result), terminateFlag.load());
    }
    catch (...)
    {
        cleanup();
        throw;
    }
}

std::optional<RequestAndBufferInfo> takeRequestNotification(
    BaseTransferAgent* agent, std::string const& remoteAgentName, int timeoutMs)
{
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (std::chrono::steady_clock::now() < deadline)
    {
        auto notifs = agent->getNotifiedSyncMessages();
        auto it = notifs.find(remoteAgentName);
        if (it != notifs.end())
        {
            for (auto const& raw : it->second)
            {
                std::stringstream ss(raw);
                auto notificationInfo = NotificationInfo::deserialize(ss);
                if (std::holds_alternative<RequestAndBufferInfo>(notificationInfo.mInfo))
                {
                    return std::get<RequestAndBufferInfo>(notificationInfo.mInfo);
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return std::nullopt;
}

} // namespace

std::vector<std::string> getAvailableBackends()
{
    std::vector<std::string> backends;

#ifdef TEST_NIXL_BACKEND
    backends.push_back("nixl");
#endif

#ifdef TEST_MOONCAKE_BACKEND
    backends.push_back("mooncake");
#endif

    return backends;
}

bool needSkipTest(std::string const& backend, std::string& skipReason)
{
    bool skip = false;
    try
    {
        auto& loader = tensorrt_llm::executor::kv_cache::DynLibLoader::getInstance();

        if (backend == "nixl")
        {
            using CreateNixlFuncType = std::unique_ptr<tensorrt_llm::executor::kv_cache::BaseTransferAgent> (*)(
                tensorrt_llm::executor::kv_cache::BaseAgentConfig const*);
            auto* func = loader.getFunctionPointer<CreateNixlFuncType>(
                "libtensorrt_llm_nixl_wrapper.so", "createNixlTransferAgent");
        }
        else if (backend == "mooncake")
        {
            using CreateMooncakeFuncType = std::unique_ptr<tensorrt_llm::executor::kv_cache::BaseTransferAgent> (*)(
                tensorrt_llm::executor::kv_cache::BaseAgentConfig const*);
            auto* func = loader.getFunctionPointer<CreateMooncakeFuncType>(
                "libtensorrt_llm_mooncake_wrapper.so", "createMooncakeTransferAgent");
        }
        else
        {
            skip = true;
            skipReason = "Unknown backend: " + backend;
        }
    }
    catch (std::exception const& e)
    {
        std::string error = e.what();
        std::string libName
            = (backend == "nixl") ? "libtensorrt_llm_nixl_wrapper.so" : "libtensorrt_llm_mooncake_wrapper.so";
        if (error.find(libName) != std::string::npos)
        {
            skip = true;
            skipReason = error;
        }
    }
    return skip;
}

class AgentCommTest : public ::testing::TestWithParam<std::string>
{
protected:
    void SetUp() override
    {
        backend = GetParam();
        std::string skipReason;
        if (needSkipTest(backend, skipReason))
        {
            GTEST_SKIP() << skipReason;
        }

        if (backend == "nixl")
        {
            setenv("TRTLLM_USE_NIXL_KVCACHE", "1", 1);
        }
        else if (backend == "mooncake")
        {
            setenv("TRTLLM_USE_MOONCAKE_KVCACHE", "1", 1);
        }

        auto constexpr numLayers = 8;
        auto constexpr numHeads = 16;
        auto constexpr sizePerHead = 1024;
        auto constexpr tokensPerBlock = 32;
        auto constexpr maxBlocksPerSeq = 10;
        auto constexpr maxBeamWidth = 4;
        auto constexpr sinkTokenLength = 0;
        auto constexpr maxNumSequences = 8;
        auto constexpr cacheType = CacheType::kSELF;
        auto const stream = std::make_shared<CudaStream>();

        auto kvMaxNumTokens = tokensPerBlock * maxBlocksPerSeq;
        auto maxAttentionWindow = kvMaxNumTokens;
        auto inputLength = kvMaxNumTokens - tokensPerBlock - 1;
        auto numSharedBlocks = inputLength / tokensPerBlock;
        auto numBlocksPerSeq = numSharedBlocks + (maxBlocksPerSeq - numSharedBlocks) * maxBeamWidth;

        auto totalNumBlocks = maxNumSequences * numBlocksPerSeq;
        auto constexpr blocksInSecondaryPool = 0;

        auto constexpr enableBlockReuse = true;
        auto constexpr dataType = tensorrt_llm::DataType::kFLOAT;

        using BlocksPerWindow = std::map<SizeType32, std::tuple<SizeType32, SizeType32>>;
        BlocksPerWindow const blocksPerWindow
            = {{maxAttentionWindow, std::make_tuple(totalNumBlocks, blocksInSecondaryPool)}};

        mCacheManager = std::make_unique<KVCacheManager>(numLayers, numHeads, sizePerHead, tokensPerBlock,
            blocksPerWindow, maxNumSequences, maxBeamWidth, std::vector<BlockManager::SizeType32>{maxAttentionWindow},
            dataType, sinkTokenLength, stream, kvMaxNumTokens, kvMaxNumTokens, enableBlockReuse, cacheType,
            std::nullopt, nullptr, true);

        mCacheManager->allocatePools(false);

        size_t maxNumTokens = 1024;
        mTransBufferManager = std::make_unique<CacheTransBufferManager>(mCacheManager.get(), maxNumTokens);
        mCacheState = std::make_unique<CacheState>(
            numLayers, numHeads, sizePerHead, tokensPerBlock, 1, 1, 1, std::vector<SizeType32>{numLayers}, dataType);
    }

    void TearDown() override
    {
        mTransBufferManager.reset();
        mCacheManager.reset();
        mCacheState.reset();
    }

    std::string backend;
    std::unique_ptr<CacheTransBufferManager> mTransBufferManager;
    std::unique_ptr<KVCacheManager> mCacheManager;
    std::unique_ptr<CacheState> mCacheState;
};

TEST_P(AgentCommTest, AgentConnectionManagerBasic)
{
    std::vector<tensorrt_llm::batch_manager::BaseTransBufferManager*> bufferManagers{mTransBufferManager.get()};
    auto connectionManager = std::make_unique<AgentConnectionManager>(bufferManagers, *mCacheState, backend);
    ASSERT_TRUE(connectionManager != nullptr);
    ASSERT_EQ(connectionManager->getCacheTransBufferManagers().size(), bufferManagers.size());
    ASSERT_TRUE(connectionManager->getCacheTransBufferManagers().front() != nullptr);
    ASSERT_EQ(connectionManager->getDeviceId(), 0);
    ASSERT_TRUE(!connectionManager->getAgentName().empty());
    ASSERT_TRUE(connectionManager->getAgent() != nullptr);
    CommState commState = connectionManager->getCommState();
    ASSERT_TRUE(commState.isAgentState());
    ASSERT_EQ(commState.getAgentState().size(), 1);
}

TEST_P(AgentCommTest, AgentConnectionManagerConnect)
{
    std::vector<tensorrt_llm::batch_manager::BaseTransBufferManager*> bufferManagers{mTransBufferManager.get()};
    auto connectionManager0 = std::make_unique<AgentConnectionManager>(bufferManagers, *mCacheState, backend);
    auto connectionManager1 = std::make_unique<AgentConnectionManager>(bufferManagers, *mCacheState, backend);
    auto agentName0 = connectionManager0->getAgentName();
    auto agentName1 = connectionManager1->getAgentName();
    ASSERT_TRUE(!agentName0.empty());
    ASSERT_TRUE(!agentName1.empty());
    ASSERT_TRUE(agentName0 != agentName1);

    auto commState0 = connectionManager0->getCommState();
    auto commState1 = connectionManager1->getCommState();
    ASSERT_TRUE(commState0.isAgentState());
    ASSERT_TRUE(commState1.isAgentState());
    ASSERT_EQ(commState0.getAgentState().size(), 1);
    ASSERT_EQ(commState1.getAgentState().size(), 1);

    auto connection0 = connectionManager0->getConnections(commState1).at(0);

    uint64_t requestId = 2;
    auto cacheState0 = *mCacheState;
    auto cacheState1 = *mCacheState;
    tensorrt_llm::executor::DataTransceiverState dataTransceiverState0{cacheState0, commState0};
    tensorrt_llm::executor::DataTransceiverState dataTransceiverState1{cacheState1, commState1};
    tensorrt_llm::batch_manager::RequestInfo sendRequestInfo{requestId, dataTransceiverState0};
    std::vector<std::optional<size_t>> cacheBufferIds{std::optional<size_t>{0}};
    int validConnectionIdx = 0;
    // convert to AgentConnection
    auto agentConnection0 = const_cast<tensorrt_llm::executor::kv_cache::AgentConnection*>(
        dynamic_cast<tensorrt_llm::executor::kv_cache::AgentConnection const*>(connection0));
    agentConnection0->sendRequestAndBufferInfo(sendRequestInfo, cacheBufferIds, validConnectionIdx);

    tensorrt_llm::batch_manager::RequestInfo recvRequestInfo;
    auto connection1 = connectionManager1->recvConnectionAndRequestInfo(recvRequestInfo, std::atomic<bool>(false));
    ASSERT_EQ(recvRequestInfo.getRequestId(), requestId);

    auto sendBuffer = mTransBufferManager->getSendBuffer(cacheBufferIds[0].value());
    auto sendSize = 1024;
    std::vector<char> sendData(sendSize);
    std::fill(sendData.begin(), sendData.end(), 'a');

    TLLM_CUDA_CHECK(cudaMemcpy(sendBuffer->data(), sendData.data(), sendSize, cudaMemcpyHostToDevice));
    DataContext dataContext{static_cast<int>(requestId)};
    auto future = std::async(std::launch::async,
        [&]()
        {
            TLLM_CUDA_CHECK(cudaSetDevice(0));
            connection1->send(dataContext, sendBuffer->data(), sendSize);
        });
    connection0->recv(dataContext, nullptr, 0);

    future.wait();

    auto recvBuffer = mTransBufferManager->getRecvBuffer(cacheBufferIds[0].value());
    std::vector<char> recvData(sendSize);
    TLLM_CUDA_CHECK(cudaMemcpy(recvData.data(), recvBuffer->data(), sendSize, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < sendSize; i++)
    {
        ASSERT_EQ(recvData[i], 'a');
    }
    TLLM_LOG_INFO("after finish");
}

TEST_P(AgentCommTest, AgentConnectionManagerDiscardsInvalidParallelConfig)
{
    std::vector<tensorrt_llm::batch_manager::BaseTransBufferManager*> bufferManagers{mTransBufferManager.get()};
    auto const& modelCfg = mCacheState->getModelConfig();
    auto const& parCfg = mCacheState->getParallelConfig();
    auto const& attnCfg = mCacheState->getAttentionConfig();
    CacheState invalidCacheState{modelCfg.mNbKvHeadsPerLayer, modelCfg.mSizePerHead, modelCfg.mTokensPerBlock,
        parCfg.mTensorParallelism, parCfg.mPipelineParallelism, parCfg.mContextParallelism,
        parCfg.mAttentionLayerNumPerPP, mCacheState->getDataType(), attnCfg.mAttentionType, attnCfg.mKvFactor,
        /*enableAttentionDP=*/true, /*DPrank=*/0, /*DPsize=*/0};

    std::vector<std::optional<size_t>> cacheBufferIds{std::optional<size_t>{0}};
    int constexpr kValidConnectionIdx = 0;

    {
        auto connectionManager0 = std::make_unique<AgentConnectionManager>(bufferManagers, *mCacheState, backend);
        auto connectionManager1 = std::make_unique<AgentConnectionManager>(bufferManagers, *mCacheState, backend);

        auto commState0 = connectionManager0->getCommState();
        auto commState1 = connectionManager1->getCommState();
        auto connection0 = connectionManager0->getConnections(commState1).at(0);
        auto agentConnection0 = const_cast<AgentConnection*>(dynamic_cast<AgentConnection const*>(connection0));
        ASSERT_NE(agentConnection0, nullptr);

        tensorrt_llm::executor::DataTransceiverState invalidState{invalidCacheState, commState0};
        tensorrt_llm::batch_manager::RequestInfo invalidRequestInfo{10, invalidState};
        agentConnection0->sendRequestAndBufferInfo(invalidRequestInfo, cacheBufferIds, kValidConnectionIdx);

        tensorrt_llm::executor::DataTransceiverState validState{*mCacheState, commState0};
        tensorrt_llm::batch_manager::RequestInfo validRequestInfo{11, validState};
        agentConnection0->sendRequestAndBufferInfo(validRequestInfo, cacheBufferIds, kValidConnectionIdx);

        tensorrt_llm::batch_manager::RequestInfo recvRequestInfo;
        auto [connection1, recvTimedOut] = runWithBoundedTerminate(10000,
            [&](std::atomic<bool> const& terminateFlag)
            { return connectionManager1->recvConnectionAndRequestInfo(recvRequestInfo, terminateFlag); });
        ASSERT_FALSE(recvTimedOut);
        ASSERT_NE(connection1, nullptr);
        EXPECT_EQ(recvRequestInfo.getRequestId(), 11u);

        tensorrt_llm::batch_manager::RequestInfo preAckRequestInfo{12, validState};
        agentConnection0->sendRequestAndBufferInfo(preAckRequestInfo, cacheBufferIds, kValidConnectionIdx);
        auto preAckNotif
            = takeRequestNotification(connectionManager1->getAgent(), connectionManager0->getAgentName(), 10000);
        ASSERT_TRUE(preAckNotif.has_value());
        EXPECT_EQ(preAckNotif->mRequestInfo.getRequestId(), 12u);
        EXPECT_TRUE(preAckNotif->mMetadata.has_value());

        tensorrt_llm::batch_manager::RequestInfo repeatedMetaRequestInfo{15, validState};
        agentConnection0->sendRequestAndBufferInfo(repeatedMetaRequestInfo, cacheBufferIds, kValidConnectionIdx);
        tensorrt_llm::batch_manager::RequestInfo repeatedMetaRecvInfo;
        auto [repeatedMetaConn, repeatedMetaTimedOut] = runWithBoundedTerminate(10000,
            [&](std::atomic<bool> const& terminateFlag)
            { return connectionManager1->recvConnectionAndRequestInfo(repeatedMetaRecvInfo, terminateFlag); });
        ASSERT_FALSE(repeatedMetaTimedOut);
        EXPECT_EQ(repeatedMetaConn, connection1);
        EXPECT_EQ(repeatedMetaRecvInfo.getRequestId(), 15u);

        connectionManager1->getAgent()->notifySyncMessage(
            connectionManager0->getAgentName(), "undecodable-sync-notification");
        DataContext syncContext{static_cast<int>(validRequestInfo.getRequestId())};
        NotificationSyncInfo syncInfo{connectionManager0->getAgentName(), syncContext};
        std::stringstream syncStream;
        NotificationInfo::serialize(NotificationInfo{syncInfo}, syncStream);
        connectionManager1->getAgent()->notifySyncMessage(connectionManager0->getAgentName(), syncStream.str());

        auto [syncReceived, syncTimedOut] = runWithBoundedTerminate(10000,
            [&](std::atomic<bool> const& terminateFlag)
            {
                DataContext recvContext{static_cast<int>(validRequestInfo.getRequestId()), terminateFlag};
                connection0->recv(recvContext, nullptr, 0);
                return !terminateFlag.load();
            });
        ASSERT_FALSE(syncTimedOut);
        ASSERT_TRUE(syncReceived);

        tensorrt_llm::batch_manager::RequestInfo postSyncAckRequestInfo{13, validState};
        agentConnection0->sendRequestAndBufferInfo(postSyncAckRequestInfo, cacheBufferIds, kValidConnectionIdx);
        auto postSyncAckNotif
            = takeRequestNotification(connectionManager1->getAgent(), connectionManager0->getAgentName(), 10000);
        ASSERT_TRUE(postSyncAckNotif.has_value());
        EXPECT_EQ(postSyncAckNotif->mRequestInfo.getRequestId(), 13u);
        EXPECT_FALSE(postSyncAckNotif->mMetadata.has_value());

        tensorrt_llm::batch_manager::RequestInfo steadyStateRequestInfo{14, validState};
        agentConnection0->sendRequestAndBufferInfo(steadyStateRequestInfo, cacheBufferIds, kValidConnectionIdx);
        tensorrt_llm::batch_manager::RequestInfo steadyStateRecvInfo;
        auto [steadyStateConn, steadyStateTimedOut] = runWithBoundedTerminate(10000,
            [&](std::atomic<bool> const& terminateFlag)
            { return connectionManager1->recvConnectionAndRequestInfo(steadyStateRecvInfo, terminateFlag); });
        ASSERT_FALSE(steadyStateTimedOut);
        ASSERT_NE(steadyStateConn, nullptr);
        EXPECT_EQ(steadyStateRecvInfo.getRequestId(), 14u);
    }

    {
        auto connectionManager0 = std::make_unique<AgentConnectionManager>(bufferManagers, *mCacheState, backend);
        auto connectionManager1 = std::make_unique<AgentConnectionManager>(bufferManagers, *mCacheState, backend);

        auto commState0 = connectionManager0->getCommState();
        auto commState1 = connectionManager1->getCommState();
        auto connection0 = connectionManager0->getConnections(commState1).at(0);
        auto agentConnection0 = const_cast<AgentConnection*>(dynamic_cast<AgentConnection const*>(connection0));
        ASSERT_NE(agentConnection0, nullptr);

        tensorrt_llm::executor::DataTransceiverState invalidState{invalidCacheState, commState0};
        tensorrt_llm::batch_manager::RequestInfo invalidRequestInfo{20, invalidState};
        agentConnection0->sendRequestAndBufferInfo(invalidRequestInfo, cacheBufferIds, kValidConnectionIdx);

        tensorrt_llm::executor::DataTransceiverState validState{*mCacheState, commState0};
        tensorrt_llm::batch_manager::RequestInfo validRequestInfo{21, validState};
        agentConnection0->sendRequestAndBufferInfo(validRequestInfo, cacheBufferIds, kValidConnectionIdx);

        tensorrt_llm::batch_manager::RequestInfo recvRequestInfo;
        auto [connection1, recvTimedOut] = runWithBoundedTerminate(10000,
            [&](std::atomic<bool> const& terminateFlag)
            { return connectionManager1->recvConnectionAndRequestInfo(recvRequestInfo, terminateFlag); });
        ASSERT_FALSE(recvTimedOut);
        ASSERT_NE(connection1, nullptr);
        EXPECT_EQ(recvRequestInfo.getRequestId(), 21u);

        DataContext readySendContext{static_cast<int>(validRequestInfo.getRequestId())};
        ReadySignalInfo truncatedReadyInfo{connectionManager0->getAgentName(), readySendContext, true};
        std::stringstream truncatedReadyStream;
        NotificationInfo::serialize(NotificationInfo{truncatedReadyInfo}, truncatedReadyStream);
        std::string truncatedReadyPayload = truncatedReadyStream.str();
        ASSERT_FALSE(truncatedReadyPayload.empty());
        truncatedReadyPayload.pop_back();
        connectionManager1->getAgent()->notifySyncMessage(connectionManager0->getAgentName(), truncatedReadyPayload);
        connection1->sendReadySignal(readySendContext, true);

        auto [readyStatus, readyTimedOut] = runWithBoundedTerminate(10000,
            [&](std::atomic<bool> const& terminateFlag)
            {
                DataContext readyRecvContext{static_cast<int>(validRequestInfo.getRequestId()), terminateFlag};
                return agentConnection0->recvReadySignalWithStatus(readyRecvContext);
            });
        ASSERT_FALSE(readyTimedOut);
        ASSERT_TRUE(readyStatus.has_value());
        EXPECT_TRUE(*readyStatus);

        tensorrt_llm::batch_manager::RequestInfo postReadyAckRequestInfo{22, validState};
        agentConnection0->sendRequestAndBufferInfo(postReadyAckRequestInfo, cacheBufferIds, kValidConnectionIdx);
        auto postReadyAckNotif
            = takeRequestNotification(connectionManager1->getAgent(), connectionManager0->getAgentName(), 10000);
        ASSERT_TRUE(postReadyAckNotif.has_value());
        EXPECT_EQ(postReadyAckNotif->mRequestInfo.getRequestId(), 22u);
        EXPECT_FALSE(postReadyAckNotif->mMetadata.has_value());
    }
}

TEST_P(AgentCommTest, AgentConnectionManagerPropagatesPostDecodeError)
{
    std::vector<tensorrt_llm::batch_manager::BaseTransBufferManager*> bufferManagers{mTransBufferManager.get()};
    auto connectionManager0 = std::make_unique<AgentConnectionManager>(bufferManagers, *mCacheState, backend);
    auto connectionManager1 = std::make_unique<AgentConnectionManager>(bufferManagers, *mCacheState, backend);

    auto commState0 = connectionManager0->getCommState();
    auto commState1 = connectionManager1->getCommState();
    auto connection0 = connectionManager0->getConnections(commState1).at(0);
    auto agentConnection0 = const_cast<AgentConnection*>(dynamic_cast<AgentConnection const*>(connection0));
    ASSERT_NE(agentConnection0, nullptr);

    tensorrt_llm::executor::DataTransceiverState validState{*mCacheState, commState0};
    tensorrt_llm::batch_manager::RequestInfo validRequestInfo{12, validState};
    std::vector<std::optional<size_t>> cacheBufferIds{std::optional<size_t>{0}};
    agentConnection0->sendRequestAndBufferInfo(validRequestInfo, cacheBufferIds, /*validConnectionIdx=*/-1);

    tensorrt_llm::batch_manager::RequestInfo recvRequestInfo;
    auto [threw, timedOut] = runWithBoundedTerminate(5000,
        [&](std::atomic<bool> const& terminateFlag)
        {
            try
            {
                (void) connectionManager1->recvConnectionAndRequestInfo(recvRequestInfo, terminateFlag);
                return false;
            }
            catch (std::exception const& err)
            {
                EXPECT_NE(std::string(err.what()).find("negative connection index"), std::string::npos) << err.what();
                return true;
            }
        });
    EXPECT_FALSE(timedOut);
    EXPECT_TRUE(threw);
}

INSTANTIATE_TEST_SUITE_P(AvailableBackends, AgentCommTest, ::testing::ValuesIn(getAvailableBackends()),
    [](::testing::TestParamInfo<AgentCommTest::ParamType> const& info) { return info.param; });
