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

#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using namespace tensorrt_llm::executor::kv_cache::direct;

namespace
{

std::string uniqueAddress()
{
    return "@trtllm-dpc-handle-server-test-" + std::to_string(::getpid());
}

//! Exports memfds for region 0x1000 / epoch 7 only.
bool exportMemfds(std::uint64_t base, std::uint64_t epoch, std::uint32_t, std::uint32_t count, std::vector<int>& fds,
    std::string& error)
{
    if (base != 0x1000 || epoch != 7)
    {
        error = "unknown region";
        return false;
    }
    for (std::uint32_t i = 0; i < count; ++i)
    {
        fds.push_back(::memfd_create("handle-server-test", MFD_CLOEXEC));
    }
    return true;
}

} // namespace

TEST(DirectPeerCopyHandleServerTest, ServesDescriptorsAndRejectsUnknownRegions)
{
    std::string error;
    auto server = HandleServer::start(uniqueAddress(), &exportMemfds, error);
    ASSERT_NE(server, nullptr) << error;
    std::uint32_t const uid = ::geteuid();
    auto const never = [] { return false; };

    std::vector<int> fds;
    std::string detail;
    ASSERT_EQ(fetchChunkFds(uniqueAddress(), uid, 0x1000, 7, 0, kMaxFdsPerMessage, 2000ms, never, fds, detail),
        FetchStatus::kOk)
        << detail;
    EXPECT_EQ(fds.size(), kMaxFdsPerMessage);
    for (int fd : fds)
    {
        EXPECT_GE(fd, 0);
        ::close(fd);
    }

    EXPECT_EQ(fetchChunkFds(uniqueAddress(), uid, 0x1000, 8, 0, 1, 2000ms, never, fds, detail), FetchStatus::kRejected);
    EXPECT_EQ(detail, "unknown region");
    EXPECT_TRUE(fds.empty());
    EXPECT_EQ(fetchChunkFds(uniqueAddress(), uid + 1, 0x1000, 7, 0, 1, 2000ms, never, fds, detail),
        FetchStatus::kUidMismatch);
    EXPECT_EQ(fetchChunkFds(uniqueAddress(), uid, 0x1000, 7, 0, kMaxFdsPerMessage + 1, 2000ms, never, fds, detail),
        FetchStatus::kProtocolError);

    server->stop();
    EXPECT_EQ(
        fetchChunkFds(uniqueAddress(), uid, 0x1000, 7, 0, 1, 2000ms, never, fds, detail), FetchStatus::kConnectFailed);
}

TEST(DirectPeerCopyHandleServerTest, AFetchStopsWhenCancelled)
{
    // A server that never answers: the client gives up as soon as it is cancelled.
    std::string error;
    auto server = HandleServer::start(
        uniqueAddress() + "-slow",
        [](std::uint64_t, std::uint64_t, std::uint32_t, std::uint32_t, std::vector<int>&, std::string&)
        {
            std::this_thread::sleep_for(500ms);
            return false;
        },
        error);
    ASSERT_NE(server, nullptr) << error;
    std::atomic<bool> cancelled{false};
    std::thread canceller(
        [&]
        {
            std::this_thread::sleep_for(50ms);
            cancelled = true;
        });
    std::vector<int> fds;
    std::string detail;
    auto const started = std::chrono::steady_clock::now();
    EXPECT_EQ(
        fetchChunkFds(
            uniqueAddress() + "-slow", ::geteuid(), 0, 0, 0, 1, 5000ms, [&] { return cancelled.load(); }, fds, detail),
        FetchStatus::kCancelled);
    EXPECT_LT(std::chrono::steady_clock::now() - started, 400ms);
    canceller.join();
}
