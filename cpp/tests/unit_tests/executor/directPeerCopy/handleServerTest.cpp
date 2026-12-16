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

#include <string>
#include <vector>

using namespace tensorrt_llm::executor::kv_cache::direct;

namespace
{

//! Exports memfds for region 0x1000 / epoch 7 only.
std::vector<int> exportMemfds(FdRequest const& request)
{
    std::vector<int> fds;
    for (std::uint32_t i = 0; request.regionBase == 0x1000 && request.epoch == 7 && i < request.count; ++i)
    {
        fds.push_back(::memfd_create("handle-server-test", MFD_CLOEXEC));
    }
    return fds;
}

} // namespace

TEST(DirectPeerCopyHandleServerTest, ServesDescriptorsAndRefusesUnknownRegions)
{
    std::uint64_t const exporterId = 0xD1EC7000ULL + static_cast<std::uint64_t>(::getpid());
    std::string error;
    auto server = HandleServer::start(exporterId, &exportMemfds, error);
    ASSERT_NE(server, nullptr) << error;

    std::vector<int> fds;
    ASSERT_TRUE(fetchFds(exporterId, FdRequest{0x1000, 7, 0, kMaxFdsPerFetch}, fds));
    EXPECT_EQ(fds.size(), kMaxFdsPerFetch);
    for (int fd : fds)
    {
        EXPECT_GE(fd, 0);
        ::close(fd);
    }

    EXPECT_FALSE(fetchFds(exporterId, FdRequest{0x1000, 8, 0, 1}, fds));
    EXPECT_TRUE(fds.empty());
    EXPECT_FALSE(fetchFds(exporterId, FdRequest{0x1000, 7, 0, kMaxFdsPerFetch + 1}, fds));
    EXPECT_FALSE(fetchFds(exporterId + 1, FdRequest{0x1000, 7, 0, 1}, fds));

    // After the server stops, its name is gone.
    server.reset();
    EXPECT_FALSE(fetchFds(exporterId, FdRequest{0x1000, 7, 0, 1}, fds));
}
