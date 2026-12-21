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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/fdExchange.h"

#include <gtest/gtest.h>

#include <dirent.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using namespace tensorrt_llm::executor::kv_cache::direct;

namespace
{

constexpr char kMemfdName[] = "handle-server-test";

//! Exports memfds for region 0x1000 / epoch 7 only.
std::vector<int> exportMemfds(FdRequest const& request)
{
    std::vector<int> fds;
    for (std::uint32_t i = 0; request.regionBase == 0x1000 && request.epoch == 7 && i < request.count; ++i)
    {
        fds.push_back(::memfd_create(kMemfdName, MFD_CLOEXEC));
    }
    return fds;
}

//! The file descriptors of this process that refer to a memfd of exportMemfds.
int openMemfds()
{
    int count = 0;
    DIR* const directory = ::opendir("/proc/self/fd");
    for (dirent const* entry = directory != nullptr ? ::readdir(directory) : nullptr; entry != nullptr;
         entry = ::readdir(directory))
    {
        std::array<char, 256> target{};
        std::string const link = std::string("/proc/self/fd/") + entry->d_name;
        if (::readlink(link.c_str(), target.data(), target.size() - 1) > 0
            && std::string(target.data()).find(std::string("memfd:") + kMemfdName) != std::string::npos)
        {
            ++count;
        }
    }
    if (directory != nullptr)
    {
        ::closedir(directory);
    }
    return count;
}

ExportSecret makeSecret(std::uint8_t first)
{
    ExportSecret secret{};
    for (std::size_t i = 0; i < secret.size(); ++i)
    {
        secret[i] = static_cast<std::uint8_t>(first + i);
    }
    return secret;
}

using Proof = std::array<std::uint8_t, std::tuple_size_v<ExportSecret> / 2>;

//! The messages of the handle exchange, as fdExchange.cpp sends them.
struct RawRequest
{
    Proof proof;
    FdRequest request;
};

struct RawReply
{
    Proof proof;
    std::uint32_t count;
};

//! The request of a client that holds `secret`.
RawRequest rawRequest(ExportSecret const& secret, FdRequest const& request)
{
    RawRequest message{{}, request};
    std::copy_n(secret.begin(), message.proof.size(), message.proof.begin());
    return message;
}

//! A socket connected to the handle server of `exporterId`, or -1. A receive waits at most 5 s.
int connectRaw(std::uint64_t exporterId)
{
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    int const nameBytes = std::snprintf(address.sun_path + 1, sizeof(address.sun_path) - 1, "trtllm-dpc-%016llx",
        static_cast<unsigned long long>(exporterId));
    auto const length = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + nameBytes);
    int const socket = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (socket < 0 || ::connect(socket, reinterpret_cast<sockaddr const*>(&address), length) != 0)
    {
        if (socket >= 0)
        {
            ::close(socket);
        }
        return -1;
    }
    timeval const timeout{5, 0};
    (void) ::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    return socket;
}

} // namespace

TEST(DirectPeerCopyHandleServerTest, ServesDescriptorsAndRefusesUnknownRegions)
{
    std::uint64_t const exporterId = 0xD1EC7000ULL + static_cast<std::uint64_t>(::getpid());
    ExportSecret const secret = makeSecret(1);
    std::string error;
    auto server = HandleServer::start(exporterId, secret, &exportMemfds, error);
    ASSERT_NE(server, nullptr) << error;

    std::vector<int> fds;
    ASSERT_TRUE(fetchFds(exporterId, secret, FdRequest{0x1000, 7, 0, kMaxFdsPerFetch}, fds));
    EXPECT_EQ(fds.size(), kMaxFdsPerFetch);
    for (int fd : fds)
    {
        EXPECT_GE(fd, 0);
        ::close(fd);
    }

    EXPECT_FALSE(fetchFds(exporterId, secret, FdRequest{0x1000, 8, 0, 1}, fds));
    EXPECT_TRUE(fds.empty());
    EXPECT_FALSE(fetchFds(exporterId, secret, FdRequest{0x1000, 7, 0, kMaxFdsPerFetch + 1}, fds));
    EXPECT_FALSE(fetchFds(exporterId + 1, secret, FdRequest{0x1000, 7, 0, 1}, fds));

    // After the server stops, its name is gone.
    server.reset();
    EXPECT_FALSE(fetchFds(exporterId, secret, FdRequest{0x1000, 7, 0, 1}, fds));
}

// Any process can connect to the name of the server, so both ends prove the secret.
TEST(DirectPeerCopyHandleServerTest, BothEndsProveTheSecret)
{
    std::uint64_t const exporterId = 0xD1EC8000ULL + static_cast<std::uint64_t>(::getpid());
    ExportSecret const secret = makeSecret(1);
    std::string error;
    auto server = HandleServer::start(exporterId, secret, &exportMemfds, error);
    ASSERT_NE(server, nullptr) << error;
    FdRequest const request{0x1000, 7, 0, 4};
    int const memfdsBefore = openMemfds();

    // A server with another second half of the secret, such as a process that took the name of an exporter that
    // exited: the client refuses the reply and closes every file descriptor that came with it. The server serves one
    // connection at a time and closes its copies before it reads the next request, so the memfd count is stable after
    // the raw exchange below.
    ExportSecret wrongServer = secret;
    wrongServer.back() ^= 0xFF;
    std::vector<int> fds;
    EXPECT_FALSE(fetchFds(exporterId, wrongServer, request, fds));
    EXPECT_TRUE(fds.empty());

    // A client with another first half of the secret gets no reply, so it does not learn the second half: the server
    // closes the connection before it sends anything.
    ExportSecret wrongClient = secret;
    wrongClient.front() ^= 0xFF;
    int const socket = connectRaw(exporterId);
    ASSERT_GE(socket, 0);
    RawRequest const raw = rawRequest(wrongClient, request);
    EXPECT_EQ(::send(socket, &raw, sizeof(raw), MSG_NOSIGNAL), static_cast<ssize_t>(sizeof(raw)));
    RawReply reply{};
    EXPECT_EQ(::recv(socket, &reply, sizeof(reply), 0), 0);
    ::close(socket);

    EXPECT_EQ(openMemfds(), memfdsBefore);
}

// The server waits 2 s for a request. An export that takes longer does not use up the time to send the reply. The
// client waits 5 s, so it gets the reply.
TEST(DirectPeerCopyHandleServerTest, AnExportLongerThanTheRequestTimeoutIsSent)
{
    std::uint64_t const exporterId = 0xD1ECC000ULL + static_cast<std::uint64_t>(::getpid());
    ExportSecret const secret = makeSecret(11);
    std::string error;
    auto const slowExport = [](FdRequest const& request)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(2100));
        return exportMemfds(request);
    };
    auto server = HandleServer::start(exporterId, secret, slowExport, error);
    ASSERT_NE(server, nullptr) << error;
    std::vector<int> fds;
    EXPECT_TRUE(fetchFds(exporterId, secret, FdRequest{0x1000, 7, 0, 2}, fds));
    EXPECT_EQ(fds.size(), 2U);
    for (int fd : fds)
    {
        ::close(fd);
    }
}
