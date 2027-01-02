/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/executor/cache_transmission/ucx_utils/ucxCacheCommunicator.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/executor/dataTransceiverState.h"
#include "tensorrt_llm/executor/serializeUtils.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"
#include "tensorrt_llm/runtime/utils/pgUtils.h"
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <numeric>
#include <regex>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <type_traits>
#include <ucxx/address.h>
#include <ucxx/typedefs.h>
#include <unistd.h>
#include <vector>

#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>

using tensorrt_llm::pg_utils::get_world_pg;
using tensorrt_llm::pg_utils::PgHelper;

namespace tensorrt_llm::executor::kv_cache
{

class UcxCmMessage
{
public:
    enum class MessageType
    {
        GET_WORKER_ADDRESS = 1,
        SERVER_WORKER_ADDRESS = 2,
    };

    MessageType mType;
    std::optional<std::string> mWorkerAddress;

    UcxCmMessage(MessageType type, std::optional<std::string> workerAddress)
        : mType(type)
        , mWorkerAddress(std::move(workerAddress))
    {
    }

    static size_t serializedSize(UcxCmMessage const& message)
    {
        namespace su = tensorrt_llm::executor::serialize_utils;

        return su::serializedSize(message.mType) + su::serializedSize(message.mWorkerAddress);
    }

    static void serialize(UcxCmMessage const& message, std::ostream& os)
    {
        namespace su = tensorrt_llm::executor::serialize_utils;
        su::serialize(message.mType, os);
        su::serialize(message.mWorkerAddress, os);
    }

    static std::string serializeToString(UcxCmMessage const& message)
    {
        std::ostringstream oStream;
        serialize(message, oStream);
        TLLM_CHECK_WITH_INFO(oStream.good(), "Failed to serialize UCX control message");
        std::string payload = oStream.str();
        TLLM_CHECK_WITH_INFO(payload.size() == serializedSize(message), "Serialized UCX control message size mismatch");
        return payload;
    }

    static UcxCmMessage deserialize(std::string_view buffer)
    {
        using UnderlyingType = std::underlying_type_t<MessageType>;
        static_assert(sizeof(bool) == sizeof(uint8_t));

        size_t offset = 0;
        TLLM_CHECK_WITH_INFO(buffer.size() - offset >= sizeof(UnderlyingType), "Truncated UCX control message type");
        UnderlyingType rawType = 0;
        std::memcpy(&rawType, buffer.data() + offset, sizeof(rawType));
        offset += sizeof(rawType);

        MessageType type{};
        switch (rawType)
        {
        case static_cast<UnderlyingType>(MessageType::GET_WORKER_ADDRESS):
            type = MessageType::GET_WORKER_ADDRESS;
            break;
        case static_cast<UnderlyingType>(MessageType::SERVER_WORKER_ADDRESS):
            type = MessageType::SERVER_WORKER_ADDRESS;
            break;
        default: TLLM_THROW("Unknown UCX control message type: %d", static_cast<int>(rawType));
        }

        TLLM_CHECK_WITH_INFO(buffer.size() - offset >= sizeof(uint8_t), "Truncated UCX control message optional flag");
        uint8_t hasWorkerAddress = 0;
        std::memcpy(&hasWorkerAddress, buffer.data() + offset, sizeof(hasWorkerAddress));
        offset += sizeof(hasWorkerAddress);
        TLLM_CHECK_WITH_INFO(hasWorkerAddress == 0 || hasWorkerAddress == 1,
            "Invalid UCX control message optional flag: %u", static_cast<unsigned>(hasWorkerAddress));

        std::optional<std::string> workerAddress;
        if (hasWorkerAddress == 1)
        {
            TLLM_CHECK_WITH_INFO(
                buffer.size() - offset >= sizeof(size_t), "Truncated UCX control message worker address length");
            size_t addressSize = 0;
            std::memcpy(&addressSize, buffer.data() + offset, sizeof(addressSize));
            offset += sizeof(addressSize);
            TLLM_CHECK_WITH_INFO(addressSize <= buffer.size() - offset,
                "UCX control message worker address length exceeds payload size");
            workerAddress.emplace(buffer.data() + offset, addressSize);
            offset += addressSize;
        }

        TLLM_CHECK_WITH_INFO(offset == buffer.size(), "UCX control message has trailing bytes");
        return UcxCmMessage(type, std::move(workerAddress));
    }
};

std::string getLocalIpByNic(std::string const& interface, int rank)
{
    struct ifaddrs* ifaddr = nullptr;
    if (getifaddrs(&ifaddr) == -1)
    {
        TLLM_LOG_ERROR(rank,
            "getLocalIpByNic: Can't get local ip from NIC Interface. Please check whether TRTLLM_UCX_INTERFACE is set "
            "correctly.");
        return std::string{};
    }

    for (struct ifaddrs* ifa = ifaddr; ifa != nullptr; ifa = ifa->ifa_next)
    {
        if (ifa->ifa_addr == nullptr)
        {
            continue;
        }

        if (ifa->ifa_name == interface)
        {
            if (ifa->ifa_addr->sa_family == AF_INET)
            {
                char ip[INET_ADDRSTRLEN]{};
                void* addr = &((reinterpret_cast<struct sockaddr_in*>(ifa->ifa_addr))->sin_addr);
                if ((inet_ntop(AF_INET, addr, ip, sizeof(ip)) != nullptr) && std::strcmp(ip, "0.0.0.0") != 0)
                {
                    freeifaddrs(ifaddr);
                    return std::string(ip);
                }
            }
            else if (ifa->ifa_addr->sa_family == AF_INET6)
            {
                char ip[INET6_ADDRSTRLEN]{};
                void* addr = &((reinterpret_cast<struct sockaddr_in6*>(ifa->ifa_addr))->sin6_addr);
                if ((inet_ntop(AF_INET6, addr, ip, sizeof(ip)) != nullptr) && std::strncmp(ip, "fe80::", 6) != 0
                    && std::strcmp(ip, "::1") != 0)
                {
                    freeifaddrs(ifaddr);
                    return std::string(ip);
                }
            }
        }
    }

    freeifaddrs(ifaddr);
    TLLM_LOG_ERROR(
        rank, "Can't get local ip from NIC Interface. Please check whether TRTLLM_UCX_INTERFACE is set correctly.");
    return std::string{};
}

std::string getLocalIpByHostname(int rank)
{
    char hostname[256]{};
    if (gethostname(hostname, sizeof(hostname)) == -1)
    {
        TLLM_LOG_ERROR(rank, "getLocalIpByHostname: Can't get hostname");
        return std::string{};
    }

    struct addrinfo hints = {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_CANONNAME;

    struct addrinfo* res = nullptr;
    if (getaddrinfo(hostname, nullptr, &hints, &res) != 0)
    {
        TLLM_LOG_WARNING(rank, "getLocalIpByHostname: Can't get address info for hostname");
        return std::string{};
    }

    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next)
    {

        if (p->ai_family == AF_INET)
        { // IPv4
            char ip[INET_ADDRSTRLEN]{};
            struct sockaddr_in* ipv4 = reinterpret_cast<struct sockaddr_in*>(p->ai_addr);
            void* addr = &(ipv4->sin_addr);
            if ((inet_ntop(AF_INET, addr, ip, sizeof(ip)) != nullptr) && std::strcmp(ip, "127.0.0.1") != 0
                && std::strcmp(ip, "0.0.0.0") != 0)
            {
                freeaddrinfo(res);
                return std::string(ip);
            }
        }
        else if (p->ai_family == AF_INET6)
        { // IPv6
            char ip[INET6_ADDRSTRLEN]{};
            struct sockaddr_in6* ipv6 = reinterpret_cast<struct sockaddr_in6*>(p->ai_addr);
            void* addr = &(ipv6->sin6_addr);
            if ((inet_ntop(AF_INET6, addr, ip, sizeof(ip)) != nullptr) && std::strncmp(ip, "fe80::", 6) != 0
                && std::strcmp(ip, "::1") != 0)
            {
                freeaddrinfo(res);
                return std::string(ip);
            }
        }
    }

    freeaddrinfo(res);
    TLLM_LOG_WARNING(rank, "getLocalIpByHostname: Can't get local ip from hostname");
    return std::string{};
}

std::string getLocalIpByRemoteOrHostName(int rank)
{

    // Try IPv4
    struct sockaddr_in addr
    {
    };

    addr.sin_family = AF_INET;
    addr.sin_port = htons(80);
    // using google's public dns server to get the local ip which can be accessed from remote
    char const* dns_ip_v4 = "8.8.8.8";
    inet_pton(AF_INET, dns_ip_v4, &addr.sin_addr);

    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock != -1)
    {
        if (connect(sock, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != -1)
        {
            socklen_t addr_len = sizeof(addr);
            if (getsockname(sock, reinterpret_cast<struct sockaddr*>(&addr), &addr_len) != -1)
            {
                char ip[INET_ADDRSTRLEN]{};
                inet_ntop(AF_INET, &addr.sin_addr, ip, sizeof(ip));
                close(sock);
                return std::string(ip);
            }
        }
        close(sock);
    }

    // Try IPv6
    struct sockaddr_in6 addr6
    {
    };

    addr6.sin6_family = AF_INET6;
    addr6.sin6_port = htons(80);
    // using google's public dns server
    char const* dns_ipv6 = "2001:4860:4860::8888";
    inet_pton(AF_INET6, dns_ipv6, &addr6.sin6_addr);

    sock = socket(AF_INET6, SOCK_DGRAM, 0);
    if (sock != -1)
    {
        if (connect(sock, reinterpret_cast<struct sockaddr*>(&addr6), sizeof(addr6)) != -1)
        {
            socklen_t addr_len = sizeof(addr6);
            if (getsockname(sock, reinterpret_cast<struct sockaddr*>(&addr6), &addr_len) != -1)
            {
                char ip[INET6_ADDRSTRLEN]{};
                inet_ntop(AF_INET6, &addr6.sin6_addr, ip, sizeof(ip));
                close(sock);
                return std::string(ip);
            }
        }
        close(sock);
    }

    // Try hostname
    return getLocalIpByHostname(rank);
}

static std::string getLocalIp(int rank)
{
    std::string ucxInterface = common::getEnvUCXInterface();
    std::string localIP = {};
    if (!ucxInterface.empty())
    {
        localIP = getLocalIpByNic(ucxInterface, rank);
    }
    if (localIP.empty())
    {
        localIP = getLocalIpByRemoteOrHostName(rank);
    }
    // check whether the localIP is valid
    if (localIP.empty())
    {
        TLLM_THROW("getLocalIp: Can't get local ip");
    }
    return localIP;
}

std::optional<std::pair<std::string, int>> parse_zmq_endpoint(std::string const& endpoint)
{
    std::regex ipv4_regex(R"(tcp://([\d\.]+):(\d+))");
    std::regex ipv6_regex(R"(tcp://\[([0-9a-fA-F:%\w]+)\]:(\d+))");
    std::smatch match;
    if (std::regex_match(endpoint, match, ipv4_regex))
    {
        return std::make_pair(match[1].str(), std::stoi(match[2].str()));
    }
    else if (std::regex_match(endpoint, match, ipv6_regex))
    {
        return std::make_pair(match[1].str(), std::stoi(match[2].str()));
    }
    return std::nullopt;
}

UcxConnectionManager::UcxConnectionManager()
{
    try
    {
        if (useMPI())
        {
            mRank = mpi::MpiComm::session().getRank();
            mWorldSize = mpi::MpiComm::session().getSize();
        }
        else
        {
            auto const worldPg = get_world_pg();
            if (worldPg)
            {
                mRank = worldPg->getRank();
                mWorldSize = worldPg->getSize();
                TLLM_LOG_DEBUG(mRank, "UCX using Torch process group - rank: %d, world size: %d", mRank, mWorldSize);
            }
            else
            {
                TLLM_LOG_DEBUG(mRank, "WARNING: Process group is null, defaulting to single process");
                mRank = 0;
                mWorldSize = 1;
            }
        }

        TLLM_CUDA_CHECK(cudaGetDevice(&mDevice));
        mUcxCtx = ucxx::createContext({{"RNDV_PIPELINE_ERROR_HANDLING", "y"}}, UCP_FEATURE_TAG);
        int device = mDevice;
        try
        {
            mWorkersPool.push_back(mUcxCtx->createWorker());
            mWorkersPool.back().get()->setProgressThreadStartCallback(
                [device](void* arg) { TLLM_CUDA_CHECK(cudaSetDevice(device)); }, nullptr);
            mWorkersPool.back().get()->startProgressThread(true);
        }
        catch (std::exception const& e)
        {
            std::string error = "Error creating worker and starting progress thread for rank " + std::string(e.what());
            TLLM_THROW(error);
        }
        auto workerAddressPtr = mWorkersPool.front()->getAddress();
        mWorkerAddress = workerAddressPtr->getString();
        TLLM_CHECK_WITH_INFO(!mWorkerAddress.empty(), "UCX worker address is empty");
        std::string serverReplyPayload = UcxCmMessage::serializeToString(
            UcxCmMessage(UcxCmMessage::MessageType::SERVER_WORKER_ADDRESS, mWorkerAddress));
        std::string rejectReplyPayload = UcxCmMessage::serializeToString(
            UcxCmMessage(UcxCmMessage::MessageType::SERVER_WORKER_ADDRESS, std::nullopt));

        mZmqRepSocket = zmq::socket_t(mZmqContext, zmq::socket_type::rep);
        mZmqRepSocket.set(zmq::sockopt::sndhwm, 1000);
        mZmqRepSocket.set(zmq::sockopt::linger, 0);
        std::string localIp = getLocalIp(mRank);
        if (localIp.find(':') != std::string::npos)
        {
            // ipv6
            mZmqRepSocket.set(zmq::sockopt::ipv6, 1);

            localIp = "[" + localIp + "]";
        }
        TLLM_LOG_INFO(mRank, "UcxConnectionManager::UcxConnectionManager localIp: %s", localIp.c_str());
        mZmqRepSocket.bind("tcp://" + localIp + ":*");
        mZmqRepEndpoint = mZmqRepSocket.get(zmq::sockopt::last_endpoint);
        TLLM_LOG_INFO(mRank, "UcxConnectionManager::UcxConnectionManager mZmqRepEndpoint: %s", mZmqRepEndpoint.c_str());
        auto parse_result = parse_zmq_endpoint(mZmqRepEndpoint);
        TLLM_CHECK_WITH_INFO(parse_result.has_value(), "Failed to parse ZMQ endpoint");
        auto [ip, port] = parse_result.value();
        TLLM_LOG_INFO(mRank, "UcxConnectionManager::UcxConnectionManager ip: %s, port: %d", ip.c_str(), port);

        SocketState socketState{static_cast<uint16_t>(port), ip};
        std::vector<executor::kv_cache::SocketState> socketStates(mWorldSize);

        if (mWorldSize == 1)
        {
            socketStates[0] = socketState;
        }
        else
        {
            namespace su = executor::serialize_utils;
            std::ostringstream oStream;
            su::serialize(socketState, oStream);
            auto serializedData = oStream.str();
            std::vector<char> buffer(serializedData.begin(), serializedData.end());
            std::vector<SizeType32> sizeofBuffer(mWorldSize);
            SizeType32 bufferSize = buffer.size();

            if (useMPI())
            {
                mpi::MpiComm::session().barrier();

                mpi::MpiComm::session().allgather(&bufferSize, sizeofBuffer.data(), 1, mpi::MpiType::kINT32);
                SizeType32 recvBufferSize = std::accumulate(sizeofBuffer.begin(), sizeofBuffer.end(), 0);
                std::vector<char> recvBuffer(recvBufferSize);
                std::vector<int> displs(mpi::MpiComm::session().getSize());
                for (int r = 0; r < mpi::MpiComm::session().getSize(); r++)
                {
                    displs[r] = (r == 0) ? 0 : (displs[r - 1] + sizeofBuffer[r - 1]);
                }
                mpi::MpiComm::session().allgatherv(buffer.data(), bufferSize, mpi::MpiType::kCHAR, recvBuffer.data(),
                    sizeofBuffer, displs, mpi::MpiType::kCHAR);

                // deserialize
                for (int i = 0; i < mpi::MpiComm::session().getSize(); i++)
                {
                    std::vector<char> serBuffer(
                        recvBuffer.begin() + displs[i], recvBuffer.begin() + (displs[i] + sizeofBuffer[i]));
                    su::VectorWrapBuf<char> strbuf(serBuffer);
                    std::istream is(&strbuf);
                    socketStates[i] = su::deserialize<executor::kv_cache::SocketState>(is);
                    TLLM_LOG_DEBUG(mRank, " recv  socketStates[%d]: %s", i, socketStates[i].toString().c_str());
                }
            }
            else
            {
                auto const worldPg = get_world_pg();
                PgHelper pgh{worldPg};
                PGCHECK_THROW(worldPg->barrier());

                PGCHECK_THROW(pgh.allgather(&bufferSize, std::ref(sizeofBuffer), {}));
                SizeType32 recvBufferSize = std::accumulate(sizeofBuffer.begin(), sizeofBuffer.end(), 0);
                std::vector<char> recvBuffer(recvBufferSize);

                PGCHECK_THROW(pgh.allgatherv(std::ref(buffer), std::ref(recvBuffer), std::cref(sizeofBuffer), {}));

                // deserialize
                char* begin = reinterpret_cast<char*>(recvBuffer.data());
                for (int r = 0; r < mWorldSize; ++r)
                {
                    std::vector<char> serBuffer(begin, begin + sizeofBuffer[r]);
                    begin += sizeofBuffer[r];
                    su::VectorWrapBuf<char> strbuf(serBuffer);
                    std::istream is(&strbuf);
                    socketStates[r] = su::deserialize<executor::kv_cache::SocketState>(is);
                    TLLM_LOG_DEBUG(mRank, " recv socketStates[%d]: %s", r, socketStates[r].toString().c_str());
                }
            }
        }
        mCommState = CommState(socketStates, mRank);
        TLLM_LOG_DEBUG(mRank, " ***** UCX    mCommState: %s", mCommState.toString().c_str());

        mZmqRepThread = std::thread(
            [this, serverReplyPayload = std::move(serverReplyPayload),
                rejectReplyPayload = std::move(rejectReplyPayload)]()
            {
                struct RunningGuard
                {
                    std::atomic<bool>& flag;

                    ~RunningGuard()
                    {
                        flag.store(false, std::memory_order_release);
                    }
                };
                RunningGuard runningGuard{mIsRunning};

                auto sendReply = [&](std::string const& payload) -> bool
                {
                    while (mIsRunning.load(std::memory_order_acquire))
                    {
                        try
                        {
                            auto sent = payload.empty()
                                ? mZmqRepSocket.send(zmq::message_t{}, zmq::send_flags::none)
                                : mZmqRepSocket.send(zmq::buffer(payload), zmq::send_flags::none);
                            if (sent.has_value())
                            {
                                return true;
                            }
                            TLLM_LOG_ERROR(
                                mRank, "UcxConnectionManager ZMQ reply send returned no value; stopping listener");
                            return false;
                        }
                        catch (zmq::error_t const& sendErr)
                        {
                            if (sendErr.num() == EINTR)
                            {
                                continue;
                            }
                            if (sendErr.num() == ETERM || !mIsRunning.load(std::memory_order_acquire))
                            {
                                return false;
                            }
                            TLLM_LOG_ERROR(mRank,
                                "UcxConnectionManager failed to send ZMQ reply (%s); stopping listener",
                                sendErr.what());
                            return false;
                        }
                    }
                    return false;
                };

                try
                {
                    while (mIsRunning.load(std::memory_order_acquire))
                    {
                        zmq::message_t message;
                        try
                        {
                            auto ret = mZmqRepSocket.recv(message);
                            if (!ret.has_value())
                            {
                                TLLM_LOG_ERROR(
                                    mRank, "UcxConnectionManager ZMQ recv returned no value; stopping listener");
                                break;
                            }
                        }
                        catch (zmq::error_t const& e)
                        {
                            if (e.num() == EINTR)
                            {
                                continue;
                            }
                            if (e.num() == ETERM || !mIsRunning.load(std::memory_order_acquire))
                            {
                                break;
                            }
                            if (e.num() == EFSM)
                            {
                                TLLM_LOG_ERROR(mRank,
                                    "UcxConnectionManager ZMQ socket state error (%s); stopping listener", e.what());
                                break;
                            }
                            TLLM_LOG_WARNING(mRank, "UcxConnectionManager ZMQ recv error: %s", e.what());
                            continue;
                        }

                        bool const isMultipart = message.more();
                        bool drainOk = true;
                        while (message.more())
                        {
                            zmq::message_t extraFrame;
                            try
                            {
                                auto extraRet = mZmqRepSocket.recv(extraFrame);
                                if (!extraRet.has_value())
                                {
                                    drainOk = false;
                                    break;
                                }
                                message.swap(extraFrame);
                            }
                            catch (zmq::error_t const& drainErr)
                            {
                                if (drainErr.num() == EINTR)
                                {
                                    continue;
                                }
                                drainOk = false;
                                if (drainErr.num() != ETERM && mIsRunning.load(std::memory_order_acquire))
                                {
                                    TLLM_LOG_ERROR(mRank,
                                        "UcxConnectionManager failed draining multipart ZMQ frame (%s); stopping "
                                        "listener",
                                        drainErr.what());
                                }
                                break;
                            }
                        }
                        if (!drainOk)
                        {
                            break;
                        }

                        std::string const* replyPayload = &rejectReplyPayload;
                        struct StartGateGuard
                        {
                            std::optional<std::promise<bool>> gate;

                            void release(bool proceed)
                            {
                                if (gate.has_value())
                                {
                                    gate->set_value(proceed);
                                    gate.reset();
                                }
                            }

                            ~StartGateGuard()
                            {
                                release(false);
                            }
                        } startGate;

                        if (isMultipart)
                        {
                            TLLM_LOG_WARNING(mRank, "UcxConnectionManager rejected multipart ZMQ control message");
                        }
                        else
                        {
                            try
                            {
                                std::string_view recvView(static_cast<char const*>(message.data()), message.size());
                                UcxCmMessage ucxCmessage = UcxCmMessage::deserialize(recvView);
                                if (ucxCmessage.mType == UcxCmMessage::MessageType::GET_WORKER_ADDRESS)
                                {
                                    TLLM_CHECK_WITH_INFO(
                                        ucxCmessage.mWorkerAddress.has_value() && !ucxCmessage.mWorkerAddress->empty(),
                                        "UCX GET_WORKER_ADDRESS missing workerAddress");
                                    auto workerAddressPtr
                                        = ucxx::createAddressFromString(ucxCmessage.mWorkerAddress.value());
                                    auto preparedEndpoint
                                        = mWorkersPool.front()->createEndpointFromWorkerAddress(workerAddressPtr, true);
                                    std::promise<bool> gate;
                                    std::future<bool> signal = gate.get_future();
                                    scheduleResponderConnection(std::move(preparedEndpoint), std::move(signal));
                                    startGate.gate.emplace(std::move(gate));
                                    replyPayload = &serverReplyPayload;
                                }
                                else
                                {
                                    TLLM_LOG_WARNING(mRank,
                                        "UcxConnectionManager rejected unexpected ZMQ control message type: %d",
                                        static_cast<int>(ucxCmessage.mType));
                                }
                            }
                            catch (std::exception const& e)
                            {
                                TLLM_LOG_WARNING(
                                    mRank, "UcxConnectionManager rejected invalid ZMQ control message: %s", e.what());
                            }
                        }

                        bool const sent = sendReply(*replyPayload);
                        startGate.release(sent);
                        if (!sent)
                        {
                            break;
                        }
                    }
                }
                catch (std::exception const& e)
                {
                    TLLM_LOG_ERROR(mRank, "UcxConnectionManager ZMQ receive thread fatal error: %s", e.what());
                }
                catch (...)
                {
                    TLLM_LOG_ERROR(mRank, "UcxConnectionManager ZMQ receive thread unknown fatal error");
                }
            });
    }
    catch (std::exception const& e)
    {
        std::string error = std::string("Error in UcxConnectionManager initialization for rank ") + e.what();
        TLLM_THROW(error);
    }
}

UcxConnectionManager::~UcxConnectionManager()
{
    TLLM_LOG_DEBUG(mRank, "UcxConnectionManager::~UcxConnectionManager");

    mIsRunning.store(false, std::memory_order_release);
    mZmqContext.shutdown();
    if (mZmqRepThread.joinable())
    {
        mZmqRepThread.join();
    }
    mZmqRepSocket.close();

    std::unordered_map<UcxConnection::ConnectionIdType, std::shared_ptr<ucxx::Endpoint>> pendingEndpoints;
    {
        std::scoped_lock lock(mResponderHandshakeMutex);
        mResponderShuttingDown = true;
        pendingEndpoints.swap(mPendingResponderEndpoints);
    }

    for (auto& [connId, endpoint] : pendingEndpoints)
    {
        if (endpoint != nullptr)
        {
            endpoint->cancelInflightRequestsBlocking(0);
            endpoint->closeBlocking(0);
        }
    }

    std::map<UcxConnection::ConnectionIdType, std::shared_future<void>> pendingFutures;
    {
        std::scoped_lock lock(mConnectionFuturesMutex);
        pendingFutures.swap(mConnectionFutures);
    }
    for (auto& [connId, future] : pendingFutures)
    {
        if (future.valid())
        {
            try
            {
                future.get();
            }
            catch (std::exception const& e)
            {
                TLLM_LOG_WARNING(mRank, "Error finishing UCX connection %lu during shutdown: %s", connId, e.what());
            }
        }
    }
    pendingFutures.clear();

    for (auto& [connId, endpoint] : pendingEndpoints)
    {
        if (endpoint != nullptr)
        {
            auto const remaining = endpoint->getCancelingSize();
            if (remaining > 0)
            {
                TLLM_LOG_WARNING(
                    mRank, "UCX connection %lu still has %zu canceling requests during shutdown", connId, remaining);
            }
        }
    }
    pendingEndpoints.clear();

    for (auto& worker : mWorkersPool)
    {
        worker->stopProgressThread();
    }
    mZmqContext.close();
    TLLM_LOG_DEBUG(mRank, "END UcxConnectionManager::~UcxConnectionManager");
}

void UcxConnectionManager::scheduleResponderConnection(
    std::shared_ptr<ucxx::Endpoint> newEp, std::future<bool> startSignal)
{
    UcxConnection::ConnectionIdType connectionId = getNewConnectionId(newEp);
    std::scoped_lock lock(mConnectionFuturesMutex, mResponderHandshakeMutex);
    TLLM_CHECK_WITH_INFO(!mResponderShuttingDown, "UCX connection manager is shutting down");

    auto [futureIt, futureInserted] = mConnectionFutures.emplace(connectionId, std::shared_future<void>{});
    TLLM_CHECK(futureInserted);
    try
    {
        mPendingResponderEndpoints.emplace(connectionId, newEp);
        futureIt->second = std::async(std::launch::async,
            [this, connectionId, ep = std::move(newEp), signal = std::move(startSignal)]() mutable
            {
                auto localEp = std::move(ep);
                struct PendingCleanup
                {
                    UcxConnectionManager* manager;
                    UcxConnection::ConnectionIdType id;

                    ~PendingCleanup()
                    {
                        std::scoped_lock cleanupLock(manager->mResponderHandshakeMutex);
                        manager->mPendingResponderEndpoints.erase(id);
                    }
                } pendingCleanup{this, connectionId};

                if (!signal.get())
                {
                    return;
                }
                std::shared_ptr<UcxConnection> connection
                    = std::make_shared<UcxConnection>(connectionId, std::move(localEp), this, false);
                std::scoped_lock connLock(mConnectionsMutex);
                mConnections.emplace(connectionId, std::move(connection));
            }).share();
    }
    catch (...)
    {
        mPendingResponderEndpoints.erase(connectionId);
        mConnectionFutures.erase(futureIt);
        throw;
    }
}

void UcxConnectionManager::addConnection(std::string const& workerAddress)
{
    try
    {
        auto workerAddressPtr = ucxx::createAddressFromString(workerAddress);
        auto newEp = mWorkersPool.front()->createEndpointFromWorkerAddress(workerAddressPtr, true);
        std::promise<bool> readyGate;
        readyGate.set_value(true);
        scheduleResponderConnection(std::move(newEp), readyGate.get_future());
    }
    catch (std::exception const& e)
    {
        std::string error = "Error in addConnection(connRequest) for rank " + std::to_string(mRank) + ": " + e.what();
        TLLM_THROW(error);
    }
}

std::string build_zmq_endpoint(std::string const& ip, uint16_t port)
{
    std::ostringstream oss;

    std::regex ipv6_regex(R"([0-9a-fA-F]*:[0-9a-fA-F]*:[0-9a-fA-F]*.*)");
    if (std::regex_match(ip, ipv6_regex) && ip.find(':') != std::string::npos)
    {
        oss << "tcp://[" << ip << "]:" << port;
    }
    else
    {
        oss << "tcp://" << ip << ":" << port;
    }

    return oss.str();
}

UcxConnection::ConnectionIdType UcxConnectionManager::addConnection(std::string const& ip, uint16_t port)
{
    static std::mutex sAddConnectionIPMutex;
    try
    {
        std::shared_ptr<UcxConnection> connection;
        UcxConnection::ConnectionIdType connectionId = 0;
        {
            std::scoped_lock addConnectionIPLock(sAddConnectionIPMutex);
            // This lock ensures that only one thread can create an endpoint from hostname and establish a UCX
            // connection at a time, guaranteeing that the only one listener will send connectionId to requester in the
            // same time.
            auto reqSocket = zmq::socket_t(mZmqContext, zmq::socket_type::req);
            reqSocket.set(zmq::sockopt::ipv6, 1);
            reqSocket.set(zmq::sockopt::linger, 0);
            reqSocket.connect(build_zmq_endpoint(ip, port));
            UcxCmMessage getWorkerAddressMessage(UcxCmMessage::MessageType::GET_WORKER_ADDRESS, mWorkerAddress);
            std::string getWorkerAddressMessageStr = UcxCmMessage::serializeToString(getWorkerAddressMessage);
            auto sent = reqSocket.send(zmq::buffer(getWorkerAddressMessageStr), zmq::send_flags::none);
            TLLM_CHECK_WITH_INFO(sent, "zmq socket.send failed");
            zmq::message_t reply;
            auto ret = reqSocket.recv(reply);
            TLLM_CHECK_WITH_INFO(ret, "zmq socket.recv failed");
            TLLM_CHECK_WITH_INFO(!reply.more(), "Unexpected multipart UCX connection reply");
            std::string_view replyView(static_cast<char const*>(reply.data()), reply.size());
            UcxCmMessage serverMessage = UcxCmMessage::deserialize(replyView);
            TLLM_CHECK_WITH_INFO(serverMessage.mType == UcxCmMessage::MessageType::SERVER_WORKER_ADDRESS,
                "serverMessage.mType is not SERVER_WORKER_ADDRESS");
            TLLM_CHECK_WITH_INFO(serverMessage.mWorkerAddress.has_value() && !serverMessage.mWorkerAddress->empty(),
                "serverMessage.mWorkerAddress is empty");
            std::string serverWorkerAddress = serverMessage.mWorkerAddress.value();
            auto serverWorkerAddressPtr = ucxx::createAddressFromString(serverWorkerAddress);
            auto newEp = mWorkersPool.front()->createEndpointFromWorkerAddress(serverWorkerAddressPtr, true);
            connectionId = getNewConnectionId(newEp);
            connection = std::make_shared<UcxConnection>(connectionId, newEp, this, true);
        }
        TLLM_CHECK(connectionId != 0);
        std::scoped_lock lock(mConnectionsMutex, mAddressToConnectionIdMutex);
        mConnections.emplace(connectionId, connection);
        std::string address = ip + ":" + std::to_string(port);
        mAddressToConnectionId[address] = connectionId;
        return connectionId;
    }
    catch (std::exception const& e)
    {
        std::string error = "Error in addConnection(ip) for rank " + std::to_string(mRank) + " ip: " + ip
            + " port: " + std::to_string(port) + ": " + e.what();
        TLLM_THROW(error);
    }
}

UcxConnection::ConnectionIdType UcxConnectionManager::getNewConnectionId(std::shared_ptr<ucxx::Endpoint> const& newEp)
{
    return mConnectionIdCounter++;
}

Connection const* UcxConnectionManager::recvConnect(DataContext const& ctx, void* data, size_t size)
{
    // Co-owned by the completion callback: the terminate path returns while the
    // cancelled request may still write the buffer and fire the callback.
    struct RecvState
    {
        std::vector<char> mBuffer;
        std::promise<void> mPromise;
    };

    auto state = std::make_shared<RecvState>();
    state->mBuffer.resize(size + sizeof(UcxConnection::ConnectionIdType));
    std::future<void> future = state->mPromise.get_future();
    auto completionCallback
        = [state](ucs_status_t, ucxx::RequestCallbackUserData) -> void { state->mPromise.set_value(); };

    std::shared_ptr<ucxx::Request> req = mWorkersPool.front()->tagRecv(state->mBuffer.data(), state->mBuffer.size(),
        ucxx::Tag(ctx.getTag()), ucxx::TagMask(0xFFFFFFFF), false, completionCallback);
    if (!req->isCompleted())
    {
        // Poll with timeout to allow checking the terminate flag
        auto const& terminate = ctx.getTransferTerminate();
        while (future.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
        {
            if (terminate.load())
            {
                req->cancel();
                return nullptr;
            }
        }
    }
    TLLM_CHECK_WITH_INFO(req->isCompleted(), "recv SendConnectionId should be completed");
    req->checkError();

    memcpy(data, state->mBuffer.data(), size);
    UcxConnection::ConnectionIdType connectionId
        = *reinterpret_cast<UcxConnection::ConnectionIdType*>(state->mBuffer.data() + size);
    std::shared_future<void> connectionFuture;
    {
        std::scoped_lock lock(mConnectionFuturesMutex);
        auto it = mConnectionFutures.find(connectionId);
        TLLM_CHECK_WITH_INFO(it != mConnectionFutures.end(),
            "connectionFuture not found In recvConnect connectionId : %lu , worldRank: %d", connectionId, mRank);
        connectionFuture = it->second;
    }
    auto const& terminate = ctx.getTransferTerminate();
    if (connectionFuture.valid())
    {
        while (connectionFuture.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
        {
            if (terminate.load())
            {
                return nullptr;
            }
        }
        {
            std::scoped_lock lock(mConnectionFuturesMutex);
            auto it = mConnectionFutures.find(connectionId);
            if (it != mConnectionFutures.end())
            {
                it->second = std::shared_future<void>{};
            }
        }
        connectionFuture.get();
    }
    if (terminate.load())
    {
        return nullptr;
    }
    std::scoped_lock lock(mConnectionsMutex);
    TLLM_CHECK_WITH_INFO(mConnections.find(connectionId) != mConnections.end(),
        "Connection not found In recvConnect connectionId: %lu , worldRank: %d", connectionId, mRank);

    TLLM_CHECK(!mConnections[connectionId]->isFromRequester());

    TLLM_LOG_DEBUG(mRank, "recvConnect connectionId: %lu , sendIDData:%lu", connectionId,
        *reinterpret_cast<uint64_t*>(state->mBuffer.data()));

    return mConnections[connectionId].get();
}

std::vector<Connection const*> UcxConnectionManager::getConnections(CommState const& state)
{
    std::vector<Connection const*> ret;
    TLLM_CHECK(state.isSocketState());
    for (auto&& scoketState : state.getSocketState())
    {
        std::string address = scoketState.mIp + ":" + std::to_string(scoketState.mPort);
        bool found = false;
        {
            std::scoped_lock lock(mAddressToConnectionIdMutex);
            found = mAddressToConnectionId.find(address) != mAddressToConnectionId.end();
        }
        if (!found)
        {
            addConnection(scoketState.mIp, scoketState.mPort);
        }
        std::scoped_lock lock(mConnectionsMutex, mAddressToConnectionIdMutex);
        TLLM_CHECK(mAddressToConnectionId.find(address) != mAddressToConnectionId.end());
        TLLM_CHECK(mConnections.find(mAddressToConnectionId[address]) != mConnections.end());
        TLLM_CHECK(mConnections[mAddressToConnectionId[address]]->isFromRequester());

        ret.emplace_back(mConnections[mAddressToConnectionId[address]].get());
    }
    return ret;
}

bool UcxConnectionManager::isRunning() const
{
    return mIsRunning;
}

CommState const& UcxConnectionManager::getCommState() const
{
    return mCommState;
}
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type-c-linkage"
#endif

std::unique_ptr<tensorrt_llm::executor::kv_cache::ConnectionManager> makeUcxConnectionManager()
{
    try
    {
        return UcxConnectionManager::create();
    }
    catch (std::exception const& e)
    {
        std::string error = "Error in makeUcxConnectionManager: " + std::string(e.what());
        TLLM_THROW(error);
    }
}

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
} // namespace tensorrt_llm::executor::kv_cache
