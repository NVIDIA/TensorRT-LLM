/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#define UCX_WRAPPER_LIB_NAME "tensorrt_llm_ucx_wrapper"

#if defined(_WIN32)
#include <windows.h>
#define dllOpen(name) LoadLibrary(name ".dll")
#define dllClose(handle) FreeLibrary(static_cast<HMODULE>(handle))
#define dllGetSym(handle, name) static_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name))
#else // For non-Windows platforms
#include <dlfcn.h>
#define dllOpen(name) dlopen("lib" name ".so", RTLD_LAZY)
#define dllClose(handle) dlclose(handle)
#define dllGetSym(handle, name) dlsym(handle, name)
#endif // defined(_WIN32)

#include "tensorrt_llm/batch_manager/cacheFormatter.h"
#include "tensorrt_llm/batch_manager/cacheTransceiver.h"
#include "tensorrt_llm/batch_manager/dataTransceiver.h"
#include "tensorrt_llm/batch_manager/kvCacheManager.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/common/tllmDataType.h"
#include "tensorrt_llm/executor/cache_transmission/mpi_utils/connection.h"
#include "tensorrt_llm/executor/dataTransceiverState.h"
#include "tensorrt_llm/executor/executor.h"
#include "tensorrt_llm/runtime/common.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"
#include "gtest/gtest.h"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <gmock/gmock.h>
#include <memory>
#include <random>
#include <tensorrt_llm/batch_manager/mlaCacheFormatter.h>
#include <tensorrt_llm/executor/cache_transmission/cacheSplitConcat.h>
#if defined(TEST_UCX_ZMQ_AVAILABLE)
#if defined(__linux__)
#include <dirent.h>
#endif // defined(__linux__)
#include <cstring>
#include <optional>
#include <thread>
#include <ucp/api/ucp.h>
#include <zmq.hpp>
#endif // defined(TEST_UCX_ZMQ_AVAILABLE)

using SizeType32 = tensorrt_llm::runtime::SizeType32;
using LlmRequest = tensorrt_llm::batch_manager::LlmRequest;
using namespace tensorrt_llm::batch_manager::kv_cache_manager;
using namespace tensorrt_llm::batch_manager;
namespace texec = tensorrt_llm::executor;

namespace
{
std::mutex mDllMutex;

std::unique_ptr<texec::kv_cache::ConnectionManager> makeOneUcxConnectionManager()
{
    std::lock_guard<std::mutex> lock(mDllMutex);
    void* WrapperLibHandle{nullptr};
    WrapperLibHandle = dllOpen(UCX_WRAPPER_LIB_NAME);
    TLLM_CHECK_WITH_INFO(WrapperLibHandle != nullptr, "UCX wrapper library is not open correctly.");
    auto load_sym = [](void* handle, char const* name)
    {
        void* ret = dllGetSym(handle, name);

        TLLM_CHECK_WITH_INFO(ret != nullptr,
            "Unable to load UCX wrapper library symbol, possible cause is that TensorRT LLM library is not "
            "built with UCX support, please rebuild in UCX-enabled environment.");
        return ret;
    };
    std::unique_ptr<tensorrt_llm::executor::kv_cache::ConnectionManager> (*makeUcxConnectionManager)();
    *(void**) (&makeUcxConnectionManager) = load_sym(WrapperLibHandle, "makeUcxConnectionManager");
    return makeUcxConnectionManager();
}

class UcxCommTest : public ::testing::Test
{
};

using DataContext = tensorrt_llm::executor::kv_cache::DataContext;
using TransceiverTag = tensorrt_llm::batch_manager::TransceiverTag;

#if defined(TEST_UCX_ZMQ_AVAILABLE)
void verifyHostTransfer(texec::kv_cache::ConnectionManager& senderMgr, texec::kv_cache::ConnectionManager& receiverMgr)
{
    auto connections = senderMgr.getConnections(receiverMgr.getCommState());
    ASSERT_EQ(connections.size(), 1U);

    TransceiverTag::Id sendId = TransceiverTag::Id::REQUEST_SEND;
    TransceiverTag::Id recvId{};
    connections[0]->send(DataContext{TransceiverTag::kID_TAG}, &sendId, sizeof(sendId));
    auto peerConn = receiverMgr.recvConnect(DataContext{TransceiverTag::kID_TAG}, &recvId, sizeof(recvId));
    ASSERT_NE(peerConn, nullptr);
    EXPECT_EQ(recvId, sendId);

    std::vector<char> sendBuf = {'u', 'c', 'x', 'o', 'k', '1', '2', '3'};
    std::vector<char> recvBuf(sendBuf.size(), '\0');
    connections[0]->send(DataContext{0x74}, sendBuf.data(), sendBuf.size());
    peerConn->recv(DataContext{0x74}, recvBuf.data(), recvBuf.size());
    EXPECT_EQ(recvBuf, sendBuf);
}

#endif // defined(TEST_UCX_ZMQ_AVAILABLE)

TEST_F(UcxCommTest, recvConnectCancellation)
{
    try
    {
        auto connectionManager = makeOneUcxConnectionManager();
        ASSERT_NE(connectionManager, nullptr);

        std::atomic<bool> transferTerminate{false};
        TransceiverTag::Id id;
        auto receiveFuture = std::async(std::launch::async,
            [&]() {
                return connectionManager->recvConnect(
                    DataContext{TransceiverTag::kID_TAG, transferTerminate}, &id, sizeof(id));
            });

        constexpr auto kReceiveStartPeriod = std::chrono::milliseconds{100};
        constexpr auto kCancellationTimeout = std::chrono::seconds{5};
        ASSERT_EQ(receiveFuture.wait_for(kReceiveStartPeriod), std::future_status::timeout);

        transferTerminate.store(true, std::memory_order_relaxed);
        ASSERT_EQ(receiveFuture.wait_for(kCancellationTimeout), std::future_status::ready);
        EXPECT_EQ(receiveFuture.get(), nullptr);
    }
    catch (std::exception const& e)
    {
        std::string error = e.what();
        if (error.find("UCX wrapper library is not open correctly") != std::string::npos
            || error.find("Unable to load UCX wrapper library symbol") != std::string::npos)
        {
            GTEST_SKIP() << "UCX wrapper library is not open correctly. Skip this test case.";
        }

        throw e;
    }
}

TEST_F(UcxCommTest, Basic)
{

    try
    {
        TransceiverTag::Id id1;
        TransceiverTag::Id id2;

        auto connectionManager1 = makeOneUcxConnectionManager();
        EXPECT_NE(connectionManager1, nullptr);
        auto connectionManager2 = makeOneUcxConnectionManager();
        EXPECT_NE(connectionManager2, nullptr);
        auto CommState1 = connectionManager1->getCommState();
        auto CommState2 = connectionManager2->getCommState();
        ASSERT_EQ(CommState1.isSocketState(), true);
        ASSERT_EQ(CommState2.isSocketState(), true);

        auto connections1 = connectionManager2->getConnections(CommState1);
        ASSERT_EQ(connections1.size(), 1);
        auto connection1 = connections1[0];
        id1 = TransceiverTag::Id::REQUEST_SEND;
        connection1->send(DataContext{TransceiverTag::kID_TAG}, &id1, sizeof(id1));

        auto connection1Peer = connectionManager1->recvConnect(DataContext{TransceiverTag::kID_TAG}, &id2, sizeof(id2));
        ASSERT_EQ(id2, id1);
        constexpr size_t bufferSize = 1024;
        std::vector<char> buffer(bufferSize);
        // Fill buffer with random data
        std::generate(buffer.begin(), buffer.end(), []() { return static_cast<char>(std::rand()); });

        connection1->send(DataContext{0x74}, buffer.data(), buffer.size());

        std::vector<char> recvBuffer(buffer.size());

        connection1Peer->recv(DataContext{0x74}, recvBuffer.data(), recvBuffer.size());

        ASSERT_EQ(memcmp(buffer.data(), recvBuffer.data(), buffer.size()), 0);

        // Test with CUDA memory
        tensorrt_llm::runtime::BufferManager bufferManager{std::make_shared<tensorrt_llm::runtime::CudaStream>()};

        // Create and fill source CUDA buffer with random data
        auto srcBuffer = bufferManager.gpu(buffer.size(), tensorrt_llm::DataType::kINT8);
        bufferManager.copy(buffer.data(), *srcBuffer);
        bufferManager.getStream().synchronize();

        auto dstBuffer = bufferManager.gpu(buffer.size(), tensorrt_llm::DataType::kINT8);

        // Send CUDA buffer using connection1
        connection1->send(DataContext{0x75}, srcBuffer->data(), srcBuffer->getSizeInBytes());

        // Receive into CUDA buffer using connection1Peer
        connection1Peer->recv(DataContext{0x75}, dstBuffer->data(), dstBuffer->getSizeInBytes());

        std::vector<char> recvCudaBuffer(buffer.size());
        bufferManager.copy(*dstBuffer, recvCudaBuffer.data(), dstBuffer->getMemoryType());
        bufferManager.getStream().synchronize();

        ASSERT_EQ(memcmp(buffer.data(), recvCudaBuffer.data(), buffer.size()), 0);
    }
    catch (std::exception const& e)
    {
        std::string error = e.what();
        if (error.find("UCX wrapper library is not open correctly") != std::string::npos
            || error.find("Unable to load UCX wrapper library symbol") != std::string::npos)
        {
            GTEST_SKIP() << "UCX wrapper library is not open correctly. Skip this test case.";
        }

        throw e;
    }
}

#if defined(TEST_UCX_ZMQ_AVAILABLE)
TEST_F(UcxCommTest, InvalidControlMessagesKeepListenerRunning)
{
    try
    {
        auto connectionManager = makeOneUcxConnectionManager();
        ASSERT_NE(connectionManager, nullptr);

        auto const& commState = connectionManager->getCommState();
        ASSERT_TRUE(commState.isSocketState());
        auto const& socketState = commState.getSocketState().at(commState.getSelfIdx());
        auto const host
            = socketState.mIp.find(':') == std::string::npos ? socketState.mIp : "[" + socketState.mIp + "]";
        auto const endpoint = "tcp://" + host + ":" + std::to_string(socketState.mPort);

        zmq::context_t context;
        zmq::socket_t reqSocket(context, zmq::socket_type::req);
        reqSocket.set(zmq::sockopt::ipv6, 1);
        reqSocket.set(zmq::sockopt::linger, 0);
        reqSocket.set(zmq::sockopt::rcvtimeo, 5000);
        reqSocket.set(zmq::sockopt::sndtimeo, 5000);
        reqSocket.connect(endpoint);

        auto sendAndExpectEmptyReply = [&](std::vector<std::string> const& frames)
        {
            for (size_t idx = 0; idx < frames.size(); ++idx)
            {
                auto flags = (idx + 1 < frames.size()) ? zmq::send_flags::sndmore : zmq::send_flags::none;
                ASSERT_TRUE(reqSocket.send(zmq::buffer(frames[idx]), flags).has_value());
            }
            zmq::message_t reply;
            ASSERT_TRUE(reqSocket.recv(reply).has_value());
            EXPECT_EQ(reply.size(), 0U);
            EXPECT_TRUE(connectionManager->isRunning());
        };

        sendAndExpectEmptyReply({""});
        sendAndExpectEmptyReply({"invalid"});
        sendAndExpectEmptyReply({"part1", "part2"});

        auto peerConnectionManager = makeOneUcxConnectionManager();
        ASSERT_NE(peerConnectionManager, nullptr);
        verifyHostTransfer(*peerConnectionManager, *connectionManager);
    }
    catch (std::exception const& e)
    {
        std::string error = e.what();
        if (error.find("UCX wrapper library is not open correctly") != std::string::npos
            || error.find("Unable to load UCX wrapper library symbol") != std::string::npos)
        {
            GTEST_SKIP() << "UCX wrapper library is not open correctly. Skip this test case.";
        }

        throw;
    }
}

TEST_F(UcxCommTest, RequesterRecoversFromInvalidReply)
{
    try
    {
        auto requester = makeOneUcxConnectionManager();
        ASSERT_NE(requester, nullptr);

        std::string truncatedBodyReply(sizeof(int32_t) + sizeof(uint8_t) + sizeof(size_t), '\0');
        int32_t const serverReplyType = 2;
        uint8_t const hasAddress = 1;
        size_t const declaredLen = 16;
        std::memcpy(truncatedBodyReply.data(), &serverReplyType, sizeof(serverReplyType));
        truncatedBodyReply[sizeof(int32_t)] = static_cast<char>(hasAddress);
        std::memcpy(truncatedBodyReply.data() + sizeof(int32_t) + sizeof(uint8_t), &declaredLen, sizeof(declaredLen));
        truncatedBodyReply.append("test");

        std::vector<std::vector<std::string>> replies = {
            {""},
            {truncatedBodyReply},
            {"part1", "part2"},
        };

        zmq::context_t mockCtx;
        zmq::socket_t mockRep(mockCtx, zmq::socket_type::rep);
        mockRep.set(zmq::sockopt::linger, 0);
        mockRep.set(zmq::sockopt::rcvtimeo, 5000);
        mockRep.set(zmq::sockopt::sndtimeo, 5000);
        mockRep.bind("tcp://127.0.0.1:*");
        std::string const mockEndpoint = mockRep.get(zmq::sockopt::last_endpoint);
        auto const colonPos = mockEndpoint.rfind(':');
        ASSERT_NE(colonPos, std::string::npos);
        uint16_t const mockPort = static_cast<uint16_t>(std::stoi(mockEndpoint.substr(colonPos + 1)));

        std::atomic<bool> mockFailed{false};
        std::string mockError;
        auto recordMockError = [&](std::string msg)
        {
            mockFailed.store(true, std::memory_order_release);
            if (mockError.empty())
            {
                mockError = std::move(msg);
            }
        };

        std::thread mockServer(
            [&]()
            {
                try
                {
                    for (auto const& frames : replies)
                    {
                        zmq::message_t req;
                        if (!mockRep.recv(req).has_value())
                        {
                            recordMockError("mock REP timed out waiting for request");
                            return;
                        }
                        for (size_t idx = 0; idx < frames.size(); ++idx)
                        {
                            auto flags = (idx + 1 < frames.size()) ? zmq::send_flags::sndmore : zmq::send_flags::none;
                            if (!mockRep.send(zmq::buffer(frames[idx]), flags).has_value())
                            {
                                recordMockError("mock REP failed to send reply");
                                return;
                            }
                        }
                    }
                }
                catch (std::exception const& e)
                {
                    recordMockError(e.what());
                }
            });

        struct MockServerGuard
        {
            std::thread& thread;
            zmq::context_t& ctx;
            zmq::socket_t& sock;

            ~MockServerGuard()
            {
                ctx.shutdown();
                if (thread.joinable())
                {
                    thread.join();
                }
                sock.close();
            }
        } mockGuard{mockServer, mockCtx, mockRep};

        texec::kv_cache::CommState badPeerState({texec::kv_cache::SocketState{mockPort, "127.0.0.1"}}, 0);
        for (size_t idx = 0; idx < replies.size(); ++idx)
        {
            EXPECT_THROW((void) requester->getConnections(badPeerState), std::exception);
        }
        mockServer.join();
        EXPECT_FALSE(mockFailed.load(std::memory_order_acquire)) << mockError;

        auto healthyPeer = makeOneUcxConnectionManager();
        ASSERT_NE(healthyPeer, nullptr);
        verifyHostTransfer(*requester, *healthyPeer);
    }
    catch (std::exception const& e)
    {
        std::string error = e.what();
        if (error.find("UCX wrapper library is not open correctly") != std::string::npos
            || error.find("Unable to load UCX wrapper library symbol") != std::string::npos)
        {
            GTEST_SKIP() << "UCX wrapper library is not open correctly. Skip this test case.";
        }

        throw;
    }
}

TEST_F(UcxCommTest, ShutdownCancelsUnfinishedHandshake)
{
    try
    {
        auto responder = makeOneUcxConnectionManager();
        auto peer = makeOneUcxConnectionManager();
        ASSERT_NE(responder, nullptr);
        ASSERT_NE(peer, nullptr);

        // Capture a valid serialized GET_WORKER_ADDRESS frame from `peer` while replying
        // with a non-SERVER_WORKER_ADDRESS control message so `peer` throws before entering
        // its requester-side UCX handshake.
        zmq::context_t captureCtx;
        zmq::socket_t captureRep(captureCtx, zmq::socket_type::rep);
        captureRep.set(zmq::sockopt::linger, 0);
        captureRep.set(zmq::sockopt::rcvtimeo, 5000);
        captureRep.set(zmq::sockopt::sndtimeo, 5000);
        captureRep.bind("tcp://127.0.0.1:*");
        std::string const captureEndpoint = captureRep.get(zmq::sockopt::last_endpoint);
        auto const colonPos = captureEndpoint.rfind(':');
        ASSERT_NE(colonPos, std::string::npos);
        uint16_t const capturePort = static_cast<uint16_t>(std::stoi(captureEndpoint.substr(colonPos + 1)));

        std::string nonServerReply(sizeof(int32_t) + sizeof(uint8_t), '\0');
        int32_t const getWorkerAddrType = 1;
        std::memcpy(nonServerReply.data(), &getWorkerAddrType, sizeof(getWorkerAddrType));

        std::string capturedRequest;
        std::thread captureThread(
            [&]()
            {
                try
                {
                    zmq::message_t req;
                    if (captureRep.recv(req).has_value())
                    {
                        capturedRequest.assign(static_cast<char const*>(req.data()), req.size());
                        (void) captureRep.send(zmq::buffer(nonServerReply), zmq::send_flags::none);
                    }
                }
                catch (std::exception const&)
                {
                }
            });

        texec::kv_cache::CommState captureState({texec::kv_cache::SocketState{capturePort, "127.0.0.1"}}, 0);
        EXPECT_THROW((void) peer->getConnections(captureState), std::exception);
        captureThread.join();
        captureRep.close();
        captureCtx.close();
        ASSERT_FALSE(capturedRequest.empty());

        auto const& responderState = responder->getCommState();
        ASSERT_TRUE(responderState.isSocketState());
        auto const& socketState = responderState.getSocketState().at(responderState.getSelfIdx());
        auto const host
            = socketState.mIp.find(':') == std::string::npos ? socketState.mIp : "[" + socketState.mIp + "]";
        auto const responderEndpoint = "tcp://" + host + ":" + std::to_string(socketState.mPort);

        zmq::context_t clientCtx;
        zmq::socket_t reqSocket(clientCtx, zmq::socket_type::req);
        reqSocket.set(zmq::sockopt::ipv6, 1);
        reqSocket.set(zmq::sockopt::linger, 0);
        reqSocket.set(zmq::sockopt::rcvtimeo, 5000);
        reqSocket.set(zmq::sockopt::sndtimeo, 5000);
        reqSocket.connect(responderEndpoint);

        // Send one valid request and synchronize on the responder's UCX ResponserTag (0xF1)
        // handshake message via peer->recvConnect so UCX wireup and responder tagSend are
        // observed complete before teardown, leaving the responder awaiting the peer's reply ID.
        constexpr uint64_t kResponderHandshakeTag = 0xF1;
        char dummy = 0;
        ASSERT_TRUE(reqSocket.send(zmq::buffer(capturedRequest), zmq::send_flags::none).has_value());
        zmq::message_t reply;
        ASSERT_TRUE(reqSocket.recv(reply).has_value());
        ASSERT_GT(reply.size(), 0U);
        EXPECT_THROW((void) peer->recvConnect(DataContext{kResponderHandshakeTag}, &dummy, 0), std::exception);
        reqSocket.close();
        clientCtx.close();

        // Destroy responder while its handshake awaits a peer ID that will never arrive.
        responder.reset();
    }
    catch (std::exception const& e)
    {
        std::string error = e.what();
        if (error.find("UCX wrapper library is not open correctly") != std::string::npos
            || error.find("Unable to load UCX wrapper library symbol") != std::string::npos)
        {
            GTEST_SKIP() << "UCX wrapper library is not open correctly. Skip this test case.";
        }

        throw;
    }
}

#if defined(__linux__)
int countOpenFds()
{
    int count = 0;
    DIR* dir = opendir("/proc/self/fd");
    if (dir == nullptr)
    {
        return -1;
    }
    while (dirent* entry = readdir(dir))
    {
        if (entry->d_name[0] != '.')
        {
            ++count;
        }
    }
    closedir(dir);
    return count;
}
#endif // defined(__linux__)

TEST_F(UcxCommTest, ShutdownReleasesDeferredSendResources)
{
#if !defined(__linux__)
    GTEST_SKIP() << "File descriptor release check requires /proc/self/fd on Linux.";
#else
    try
    {
        struct ScopedEnvVar
        {
            char const* name;
            std::optional<std::string> previous;

            ScopedEnvVar(char const* envName, char const* value)
                : name(envName)
            {
                if (char const* oldVal = std::getenv(name); oldVal != nullptr)
                {
                    previous = oldVal;
                }
                setenv(name, value, 1);
            }

            ~ScopedEnvVar()
            {
                if (previous.has_value())
                {
                    setenv(name, previous->c_str(), 1);
                }
                else
                {
                    unsetenv(name);
                }
            }
        };

        constexpr int kMeasuredIterations = 3;
        int liveUcxDelta = 0;
        int fdsAfterWarmup = -1;

        struct RawUcpPeer
        {
            ucp_context_h context{nullptr};
            ucp_worker_h worker{nullptr};
            ucp_address_t* address{nullptr};
            size_t addressLen{0};

            RawUcpPeer()
            {
                ucp_config_t* config = nullptr;
                TLLM_CHECK_WITH_INFO(ucp_config_read(nullptr, nullptr, &config) == UCS_OK, "ucp_config_read failed");
                ucp_params_t params{};
                params.field_mask = UCP_PARAM_FIELD_FEATURES;
                params.features = UCP_FEATURE_TAG;
                ucs_status_t status = ucp_init(&params, config, &context);
                ucp_config_release(config);
                TLLM_CHECK_WITH_INFO(status == UCS_OK, "ucp_init failed");

                ucp_worker_params_t workerParams{};
                workerParams.field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
                workerParams.thread_mode = UCS_THREAD_MODE_SINGLE;
                status = ucp_worker_create(context, &workerParams, &worker);
                if (status != UCS_OK)
                {
                    ucp_cleanup(context);
                    context = nullptr;
                    TLLM_THROW("ucp_worker_create failed");
                }

                status = ucp_worker_get_address(worker, &address, &addressLen);
                if (status != UCS_OK)
                {
                    ucp_worker_destroy(worker);
                    worker = nullptr;
                    ucp_cleanup(context);
                    context = nullptr;
                    TLLM_THROW("ucp_worker_get_address failed");
                }
            }

            ~RawUcpPeer()
            {
                if (address != nullptr && worker != nullptr)
                {
                    ucp_worker_release_address(worker, address);
                }
                if (worker != nullptr)
                {
                    ucp_worker_destroy(worker);
                }
                if (context != nullptr)
                {
                    ucp_cleanup(context);
                }
            }

            std::string addressString() const
            {
                return std::string(reinterpret_cast<char const*>(address), addressLen);
            }
        };

        for (int iter = 0; iter <= kMeasuredIterations; ++iter)
        {
            std::unique_ptr<texec::kv_cache::ConnectionManager> responder;
            {
                ScopedEnvVar rndvGuard("UCX_RNDV_THRESH", "0");
                responder = makeOneUcxConnectionManager();
            }
            ASSERT_NE(responder, nullptr);

            int const fdsBeforePeer = countOpenFds();
            auto peer = std::make_unique<RawUcpPeer>();
            if (iter == 1)
            {
                ASSERT_GT(fdsBeforePeer, 0);
                liveUcxDelta = countOpenFds() - fdsBeforePeer;
                ASSERT_GT(liveUcxDelta, 0);
            }
            auto const peerAddrStr = peer->addressString();

            std::string requestFrame(sizeof(int32_t) + sizeof(uint8_t) + sizeof(size_t), '\0');
            int32_t const getWorkerAddrType = 1;
            uint8_t const hasAddress = 1;
            size_t const addrSize = peerAddrStr.size();
            std::memcpy(requestFrame.data(), &getWorkerAddrType, sizeof(getWorkerAddrType));
            requestFrame[sizeof(int32_t)] = static_cast<char>(hasAddress);
            std::memcpy(requestFrame.data() + sizeof(int32_t) + sizeof(uint8_t), &addrSize, sizeof(addrSize));
            requestFrame.append(peerAddrStr);

            auto const& responderState = responder->getCommState();
            ASSERT_TRUE(responderState.isSocketState());
            auto const& socketState = responderState.getSocketState().at(responderState.getSelfIdx());
            auto const host
                = socketState.mIp.find(':') == std::string::npos ? socketState.mIp : "[" + socketState.mIp + "]";
            auto const responderEndpoint = "tcp://" + host + ":" + std::to_string(socketState.mPort);

            zmq::context_t clientCtx;
            zmq::socket_t reqSocket(clientCtx, zmq::socket_type::req);
            reqSocket.set(zmq::sockopt::ipv6, 1);
            reqSocket.set(zmq::sockopt::linger, 0);
            reqSocket.set(zmq::sockopt::rcvtimeo, 5000);
            reqSocket.set(zmq::sockopt::sndtimeo, 5000);
            reqSocket.connect(responderEndpoint);

            ASSERT_TRUE(reqSocket.send(zmq::buffer(requestFrame), zmq::send_flags::none).has_value());
            zmq::message_t reply;
            ASSERT_TRUE(reqSocket.recv(reply).has_value());
            ASSERT_GT(reply.size(), 0U);
            reqSocket.close();
            clientCtx.close();

            constexpr ucp_tag_t kResponderHandshakeTag = 0xF1;
            ucp_tag_recv_info_t tagInfo{};
            ucp_tag_message_h probed = nullptr;
            auto const probeDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (probed == nullptr && std::chrono::steady_clock::now() < probeDeadline)
            {
                ucp_worker_progress(peer->worker);
                probed = ucp_tag_probe_nb(peer->worker, kResponderHandshakeTag, ~ucp_tag_t{0}, /*remove=*/0, &tagInfo);
            }
            ASSERT_NE(probed, nullptr) << "Timed out waiting for responder handshake tagSend";
            EXPECT_EQ(tagInfo.length, sizeof(uint64_t));

            responder.reset();
            peer.reset();

            if (iter == 0)
            {
                fdsAfterWarmup = countOpenFds();
                ASSERT_GT(fdsAfterWarmup, 0);
            }
        }

        int const fdsAfterMeasured = countOpenFds();
        ASSERT_GT(fdsAfterMeasured, 0);
        EXPECT_LT(fdsAfterMeasured - fdsAfterWarmup, liveUcxDelta)
            << "liveUcxDelta=" << liveUcxDelta << " fdsAfterWarmup=" << fdsAfterWarmup
            << " fdsAfterMeasured=" << fdsAfterMeasured;
    }
    catch (std::exception const& e)
    {
        std::string error = e.what();
        if (error.find("UCX wrapper library is not open correctly") != std::string::npos
            || error.find("Unable to load UCX wrapper library symbol") != std::string::npos)
        {
            GTEST_SKIP() << "UCX wrapper library is not open correctly. Skip this test case.";
        }

        throw;
    }
#endif // !defined(__linux__)
}
#endif // defined(TEST_UCX_ZMQ_AVAILABLE)

TEST_F(UcxCommTest, multiSend)
{
    try
    {
        TransceiverTag::Id id1;
        TransceiverTag::Id id2;
        TransceiverTag::Id id1Peer;
        TransceiverTag::Id id2Peer;

        auto manager1 = makeOneUcxConnectionManager();
        auto manager2 = makeOneUcxConnectionManager();
        auto managerRecv = makeOneUcxConnectionManager();

        auto connection1 = managerRecv->getConnections(manager1->getCommState())[0];
        auto connection2 = managerRecv->getConnections(manager2->getCommState())[0];
        id1 = TransceiverTag::Id::REQUEST_SEND;
        id2 = TransceiverTag::Id::REQUEST_SEND;
        connection1->send(DataContext{TransceiverTag::kID_TAG}, &id1, sizeof(id1));
        connection2->send(DataContext{TransceiverTag::kID_TAG}, &id2, sizeof(id2));
        auto connection1Peer = manager1->recvConnect(DataContext{TransceiverTag::kID_TAG}, &id1Peer, sizeof(id1Peer));
        auto connection2Peer = manager2->recvConnect(DataContext{TransceiverTag::kID_TAG}, &id2Peer, sizeof(id2Peer));
        ASSERT_EQ(id1Peer, id1);
        ASSERT_EQ(id2Peer, id2);
        constexpr size_t bufferSize = 1024;
        std::vector<char> buffer1(bufferSize);
        std::vector<char> buffer2(bufferSize);
        std::generate(buffer1.begin(), buffer1.end(), []() { return static_cast<char>(std::rand()); });
        std::generate(buffer2.begin(), buffer2.end(), []() { return static_cast<char>(std::rand()); });

        connection1Peer->send(DataContext{0x74}, buffer1.data(), buffer1.size());
        connection2Peer->send(DataContext{0x74}, buffer2.data(), buffer2.size());

        std::vector<char> recvBuffer1(buffer1.size());
        std::vector<char> recvBuffer2(buffer2.size());
        connection2->recv(DataContext{0x74}, recvBuffer2.data(), recvBuffer2.size());
        connection1->recv(DataContext{0x74}, recvBuffer1.data(), recvBuffer1.size());
        ASSERT_EQ(memcmp(buffer1.data(), recvBuffer1.data(), buffer1.size()), 0);
        ASSERT_EQ(memcmp(buffer2.data(), recvBuffer2.data(), buffer2.size()), 0);

        tensorrt_llm::runtime::BufferManager bufferManager{std::make_shared<tensorrt_llm::runtime::CudaStream>()};

        auto srcBuffer1 = bufferManager.gpu(buffer1.size(), tensorrt_llm::DataType::kINT8);
        auto srcBuffer2 = bufferManager.gpu(buffer2.size(), tensorrt_llm::DataType::kINT8);
        bufferManager.copy(buffer1.data(), *srcBuffer1);
        bufferManager.copy(buffer2.data(), *srcBuffer2);
        bufferManager.getStream().synchronize();

        auto dstBuffer1 = bufferManager.gpu(buffer1.size(), tensorrt_llm::DataType::kINT8);
        auto dstBuffer2 = bufferManager.gpu(buffer2.size(), tensorrt_llm::DataType::kINT8);

        connection1Peer->send(DataContext{0x75}, srcBuffer1->data(), srcBuffer1->getSizeInBytes());
        connection2Peer->send(DataContext{0x75}, srcBuffer2->data(), srcBuffer2->getSizeInBytes());
        connection2->recv(DataContext{0x75}, dstBuffer2->data(), dstBuffer2->getSizeInBytes());

        connection1->recv(DataContext{0x75}, dstBuffer1->data(), dstBuffer1->getSizeInBytes());
        std::vector<char> recvCudaBuffer1(buffer1.size());
        std::vector<char> recvCudaBuffer2(buffer2.size());
        bufferManager.copy(*dstBuffer1, recvCudaBuffer1.data(), dstBuffer1->getMemoryType());
        bufferManager.copy(*dstBuffer2, recvCudaBuffer2.data(), dstBuffer2->getMemoryType());
        bufferManager.getStream().synchronize();

        ASSERT_EQ(memcmp(buffer1.data(), recvCudaBuffer1.data(), buffer1.size()), 0);
        ASSERT_EQ(memcmp(buffer2.data(), recvCudaBuffer2.data(), buffer2.size()), 0);
    }
    catch (std::exception const& e)
    {
        std::string error = e.what();
        if (error.find("UCX wrapper library is not open correctly") != std::string::npos
            || error.find("Unable to load UCX wrapper library symbol") != std::string::npos)
        {
            GTEST_SKIP() << "UCX wrapper library is not open correctly. Skip this test case.";
        }

        throw e;
    }
}

TEST_F(UcxCommTest, CommCache)
{

    try
    {
        TransceiverTag::Id id1;
        TransceiverTag::Id id2;

        auto connectionManager1 = makeOneUcxConnectionManager();
        EXPECT_NE(connectionManager1, nullptr);
        auto connectionManager2 = makeOneUcxConnectionManager();
        EXPECT_NE(connectionManager2, nullptr);
        auto CommState1 = connectionManager1->getCommState();
        auto CommState2 = connectionManager2->getCommState();
        ASSERT_EQ(CommState1.isSocketState(), true);
        ASSERT_EQ(CommState2.isSocketState(), true);

        auto connections1 = connectionManager2->getConnections(CommState1);
        ASSERT_EQ(connections1.size(), 1);
        auto connection1 = connections1[0];
        id1 = TransceiverTag::Id::REQUEST_SEND;
        connection1->send(DataContext{TransceiverTag::kID_TAG}, &id1, sizeof(id1));

        auto connection1Peer = connectionManager1->recvConnect(DataContext{TransceiverTag::kID_TAG}, &id2, sizeof(id2));
        ASSERT_EQ(id2, id1);
        auto connection1Cached = connectionManager2->getConnections(CommState1)[0];
        ASSERT_EQ(connection1Cached, connection1);
        id1 = TransceiverTag::Id::REQUEST_SEND;
        connection1Cached->send(DataContext{TransceiverTag::kID_TAG}, &id1, sizeof(id1));

        auto connection1PeerCached
            = connectionManager1->recvConnect(DataContext{TransceiverTag::kID_TAG}, &id2, sizeof(id2));
        ASSERT_EQ(id2, id1);

        ASSERT_EQ(connection1PeerCached, connection1Peer);
    }
    catch (std::exception const& e)
    {
        std::string error = e.what();
        if (error.find("UCX wrapper library is not open correctly") != std::string::npos
            || error.find("Unable to load UCX wrapper library symbol") != std::string::npos)
        {
            GTEST_SKIP() << "UCX wrapper library is not open correctly. Skip this test case.";
        }

        throw e;
    }
}

}; // namespace
