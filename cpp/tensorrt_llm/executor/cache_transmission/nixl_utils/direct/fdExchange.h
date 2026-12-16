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

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

//! Both ends of the POSIX_FD handle exchange: the HandleServer of an exporting agent, and fetchChunkFds, which an
//! importing agent calls.

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Most file descriptors one SCM_RIGHTS message may carry (Linux SCM_MAX_FD).
constexpr std::uint32_t kMaxFdsPerMessage = 253;

//! Exports POSIX file descriptors of chunks [first, first + count) of the region registered at `regionBase` with
//! `epoch`. On success fills `fds` (the server closes them after sending). On failure returns false and sets
//! `error`.
using FdExporter = std::function<bool(std::uint64_t regionBase, std::uint64_t epoch, std::uint32_t first,
    std::uint32_t count, std::vector<int>& fds, std::string& error)>;

//! The POSIX_FD handle server of one exporting agent. One thread accepts connections on a Unix seqpacket socket, from
//! peers of the same user only (SO_PEERCRED). It serves one request per connection: it exports the requested chunks,
//! sends them with SCM_RIGHTS and closes them right after. No file descriptor is held between requests.
class HandleServer
{
public:
    //! Listen on `address` ("@name", a name in the abstract Unix socket namespace) and start the thread. Returns
    //! nullptr and sets `error` when the socket cannot be set up.
    [[nodiscard]] static std::unique_ptr<HandleServer> start(
        std::string const& address, FdExporter exporter, std::string& error);

    ~HandleServer();
    HandleServer(HandleServer const&) = delete;
    HandleServer& operator=(HandleServer const&) = delete;

    //! Stop accepting and serving, and join the thread. Idempotent.
    void stop();

private:
    HandleServer(int listenFd, int wakeFd, FdExporter exporter);
    void serve();
    //! Serve the one request of `connection`.
    void serveConnection(int connection);

    int mListenFd;
    int mWakeFd;
    FdExporter mExporter;
    std::thread mThread;
};

enum class FetchStatus
{
    kOk,
    kConnectFailed,
    kUidMismatch,
    kRejected,
    kProtocolError,
    kTimeout,
    kCancelled,
};

//! Short stable name of `status`, used as an import failure reason (for example "uds_connect_failed").
[[nodiscard]] char const* fetchStatusName(FetchStatus status) noexcept;

//! Fetch the file descriptors of chunks [first, first + count) of a region from the handle server at `address`, with
//! one connection per call. Checks that the server runs as `expectedUid`. Waits at most `timeout`, in slices that
//! return early once `cancelled` returns true. On kOk the caller owns `fds`; otherwise `detail` says why.
[[nodiscard]] FetchStatus fetchChunkFds(std::string const& address, std::uint32_t expectedUid, std::uint64_t regionBase,
    std::uint64_t epoch, std::uint32_t first, std::uint32_t count, std::chrono::milliseconds timeout,
    std::function<bool()> const& cancelled, std::vector<int>& fds, std::string& detail);

} // namespace tensorrt_llm::executor::kv_cache::direct
