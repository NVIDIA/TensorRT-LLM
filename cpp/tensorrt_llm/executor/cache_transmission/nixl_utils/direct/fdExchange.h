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

#pragma once

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/exportBlob.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

//! The POSIX_FD handle exchange: the HandleServer of an exporting agent, and fetchFds, which an importing agent calls.
//! The socket is a Unix seqpacket socket in the abstract namespace, named after the exporter id. So both ends must
//! run on one host, in one network namespace, and as one user. Any process can see the name, so both ends prove that
//! they know the secret of the export: the request carries the first half of the secret, and the reply carries the
//! second half.

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Most file descriptors that one SCM_RIGHTS message carries (Linux SCM_MAX_FD).
constexpr std::uint32_t kMaxFdsPerFetch = 253;

//! The longest time that fetchFds takes.
constexpr std::chrono::milliseconds kFetchTimeout{5000};

//! Chunks [first, first + count) of the POSIX_FD region at `regionBase` that was registered with `epoch`.
struct FdRequest
{
    std::uint64_t regionBase;
    std::uint64_t epoch;
    std::uint32_t first;
    std::uint32_t count;
};

//! The handle server of one exporting agent. One thread serves one request on each connection, from clients of its
//! own user only (SO_PEERCRED) that prove the secret. It exports the file descriptors when they are requested, sends
//! them and closes them.
class HandleServer
{
public:
    //! Returns the `count` file descriptors of a request, or none to refuse it.
    using Exporter = std::function<std::vector<int>(FdRequest const&)>;

    //! Listen on the name of `exporterId` and start the thread. Returns nullptr and sets `error` on failure.
    [[nodiscard]] static std::unique_ptr<HandleServer> start(
        std::uint64_t exporterId, ExportSecret const& secret, Exporter exporter, std::string& error);

    //! Stops the thread and closes the socket. Then clients cannot connect.
    ~HandleServer();
    HandleServer(HandleServer const&) = delete;
    HandleServer& operator=(HandleServer const&) = delete;

private:
    HandleServer(int listenFd, ExportSecret const& secret, Exporter exporter);
    void serve();

    int mListenFd;
    ExportSecret const mSecret;
    Exporter mExporter;
    std::thread mThread;
};

//! Fetch the file descriptors of `request` from the handle server of `exporterId`, which has `secret`, in at most
//! kFetchTimeout. Returns false, with `fds` empty, when the server cannot be reached, runs as another user, refuses, or
//! does not prove the secret. Then every received file descriptor is closed.
[[nodiscard]] bool fetchFds(
    std::uint64_t exporterId, ExportSecret const& secret, FdRequest const& request, std::vector<int>& fds);

} // namespace tensorrt_llm::executor::kv_cache::direct
