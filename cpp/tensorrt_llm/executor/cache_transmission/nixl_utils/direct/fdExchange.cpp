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
#include "tensorrt_llm/common/logger.h"

#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <thread>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

constexpr std::uint32_t kRequestMagic = 0x44504652U; // "DPFR"
constexpr std::uint32_t kReplyMagic = 0x44504641U;   // "DPFA"
//! A connection without a request for this long is closed, so a stalled client cannot hold the server.
constexpr int kIdleConnectionMs = 2000;
//! Granularity of the client's waits; between slices it checks for cancellation.
constexpr int kClientSliceMs = 50;
constexpr std::size_t kMaxErrorBytes = 200;

struct FdRequest
{
    std::uint32_t magic;
    std::uint32_t count;
    std::uint64_t regionBase;
    std::uint64_t epoch;
    std::uint32_t first;
    std::uint32_t reserved;
};

struct FdReply
{
    std::uint32_t magic;
    std::uint32_t accepted;
    std::uint32_t count;
    std::uint32_t errorBytes;
    char error[kMaxErrorBytes];
};

//! Fill `addr` for "@name", a name in the abstract namespace. Returns the address length, or 0 for any other address.
socklen_t makeAddress(std::string const& address, sockaddr_un& addr)
{
    std::memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (address.empty() || address.front() != '@' || address.size() > sizeof(addr.sun_path))
    {
        return 0;
    }
    std::size_t const nameBytes = address.size() - 1;
    std::memcpy(addr.sun_path + 1, address.data() + 1, nameBytes);
    return static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + nameBytes);
}

bool peerUid(int socket, std::uint32_t& uid)
{
    ucred credentials{};
    socklen_t length = sizeof(credentials);
    if (::getsockopt(socket, SOL_SOCKET, SO_PEERCRED, &credentials, &length) != 0 || length != sizeof(credentials))
    {
        return false;
    }
    uid = credentials.uid;
    return true;
}

void setTimeouts(int socket, int milliseconds)
{
    timeval tv{};
    tv.tv_sec = milliseconds / 1000;
    tv.tv_usec = (milliseconds % 1000) * 1000;
    (void) ::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void) ::setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

void closeAll(std::vector<int>& fds)
{
    for (int fd : fds)
    {
        ::close(fd);
    }
    fds.clear();
}

bool sendReply(int connection, bool accepted, std::vector<int> const& fds, std::string const& error)
{
    FdReply reply{};
    reply.magic = kReplyMagic;
    reply.accepted = accepted ? 1U : 0U;
    reply.count = accepted ? static_cast<std::uint32_t>(fds.size()) : 0U;
    reply.errorBytes = static_cast<std::uint32_t>(std::min(error.size(), kMaxErrorBytes));
    std::memcpy(reply.error, error.data(), reply.errorBytes);

    iovec iov{&reply, sizeof(reply)};
    msghdr message{};
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    std::vector<char> control;
    if (reply.count > 0)
    {
        control.assign(CMSG_SPACE(sizeof(int) * fds.size()), 0);
        message.msg_control = control.data();
        message.msg_controllen = control.size();
        cmsghdr* header = CMSG_FIRSTHDR(&message);
        header->cmsg_level = SOL_SOCKET;
        header->cmsg_type = SCM_RIGHTS;
        header->cmsg_len = CMSG_LEN(sizeof(int) * fds.size());
        std::memcpy(CMSG_DATA(header), fds.data(), sizeof(int) * fds.size());
    }
    return ::sendmsg(connection, &message, MSG_NOSIGNAL) == static_cast<ssize_t>(sizeof(reply));
}

using Clock = std::chrono::steady_clock;

//! Wait until `socket` is ready for `events`, in slices, up to `deadline`.
FetchStatus waitReady(int socket, short events, Clock::time_point deadline, std::function<bool()> const& cancelled)
{
    while (true)
    {
        if (cancelled && cancelled())
        {
            return FetchStatus::kCancelled;
        }
        auto const left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0)
        {
            return FetchStatus::kTimeout;
        }
        pollfd entry{socket, events, 0};
        int const ready = ::poll(&entry, 1, static_cast<int>(std::min<long long>(left, kClientSliceMs)));
        if (ready > 0)
        {
            return FetchStatus::kOk;
        }
        if (ready < 0 && errno != EINTR)
        {
            return FetchStatus::kProtocolError;
        }
    }
}

} // namespace

char const* fetchStatusName(FetchStatus status) noexcept
{
    switch (status)
    {
    case FetchStatus::kOk: return "ok";
    case FetchStatus::kConnectFailed: return "uds_connect_failed";
    case FetchStatus::kUidMismatch: return "uds_uid_mismatch";
    case FetchStatus::kRejected: return "uds_request_rejected";
    case FetchStatus::kProtocolError: return "uds_protocol_error";
    case FetchStatus::kTimeout: return "uds_timeout";
    case FetchStatus::kCancelled: return "cancelled";
    }
    return "unknown";
}

std::unique_ptr<HandleServer> HandleServer::start(std::string const& address, FdExporter exporter, std::string& error)
{
    sockaddr_un addr{};
    socklen_t const addrLength = makeAddress(address, addr);
    if (addrLength == 0)
    {
        error = "invalid socket address '" + address + "'";
        return nullptr;
    }
    int const listenFd = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (listenFd < 0)
    {
        error = std::string("socket: ") + std::strerror(errno);
        return nullptr;
    }
    if (::bind(listenFd, reinterpret_cast<sockaddr const*>(&addr), addrLength) != 0
        || ::listen(listenFd, SOMAXCONN) != 0)
    {
        error = std::string("bind/listen: ") + std::strerror(errno);
        ::close(listenFd);
        return nullptr;
    }
    int const wakeFd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (wakeFd < 0)
    {
        error = std::string("eventfd: ") + std::strerror(errno);
        ::close(listenFd);
        return nullptr;
    }
    std::unique_ptr<HandleServer> server(new HandleServer(listenFd, wakeFd, std::move(exporter)));
    server->mThread = std::thread([raw = server.get()] { raw->serve(); });
    return server;
}

HandleServer::HandleServer(int listenFd, int wakeFd, FdExporter exporter)
    : mListenFd{listenFd}
    , mWakeFd{wakeFd}
    , mExporter{std::move(exporter)}
{
}

HandleServer::~HandleServer()
{
    stop();
    ::close(mWakeFd);
}

void HandleServer::stop()
{
    if (mThread.joinable())
    {
        std::uint64_t const one = 1;
        (void) !::write(mWakeFd, &one, sizeof(one));
        mThread.join();
    }
    if (mListenFd >= 0)
    {
        // Closing the socket removes its abstract name: new clients fail to connect.
        ::close(mListenFd);
        mListenFd = -1;
    }
}

void HandleServer::serve()
{
    std::uint32_t const ownUid = ::geteuid();
    while (true)
    {
        pollfd entries[2] = {{mListenFd, POLLIN, 0}, {mWakeFd, POLLIN, 0}};
        if (::poll(entries, 2, -1) < 0)
        {
            if (errno == EINTR)
            {
                continue;
            }
            TLLM_LOG_ERROR("DirectPeerCopy: handle server poll failed (%s); it stops", std::strerror(errno));
            return;
        }
        if (entries[1].revents != 0)
        {
            return;
        }
        int const connection = ::accept4(mListenFd, nullptr, nullptr, SOCK_CLOEXEC);
        if (connection < 0)
        {
            // The listen socket stays readable after an error such as EMFILE: wait a little before the next try.
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        std::uint32_t uid = 0;
        if (!peerUid(connection, uid) || uid != ownUid)
        {
            TLLM_LOG_WARNING("DirectPeerCopy: handle server rejected a client of uid %u (server uid %u)", uid, ownUid);
            ::close(connection);
            continue;
        }
        setTimeouts(connection, kIdleConnectionMs);
        serveConnection(connection);
        ::close(connection);
    }
}

void HandleServer::serveConnection(int connection)
{
    pollfd entries[2] = {{connection, POLLIN, 0}, {mWakeFd, POLLIN, 0}};
    int ready = 0;
    do
    {
        ready = ::poll(entries, 2, kIdleConnectionMs);
    } while (ready < 0 && errno == EINTR);
    if (ready <= 0 || entries[1].revents != 0)
    {
        return;
    }
    FdRequest request{};
    ssize_t const received = ::recv(connection, &request, sizeof(request), 0);
    if (received == 0)
    {
        return;
    }
    std::vector<int> fds;
    std::string error;
    bool accepted = false;
    if (received != static_cast<ssize_t>(sizeof(request)) || request.magic != kRequestMagic)
    {
        error = "malformed request";
    }
    else if (request.count == 0 || request.count > kMaxFdsPerMessage)
    {
        error = "bad chunk count " + std::to_string(request.count);
    }
    else
    {
        accepted = mExporter(request.regionBase, request.epoch, request.first, request.count, fds, error);
        if (accepted && fds.size() != request.count)
        {
            closeAll(fds);
            accepted = false;
            error = "exporter returned a wrong number of descriptors";
        }
    }
    (void) sendReply(connection, accepted, fds, error);
    closeAll(fds);
}

FetchStatus fetchChunkFds(std::string const& address, std::uint32_t expectedUid, std::uint64_t regionBase,
    std::uint64_t epoch, std::uint32_t first, std::uint32_t count, std::chrono::milliseconds timeout,
    std::function<bool()> const& cancelled, std::vector<int>& fds, std::string& detail)
{
    fds.clear();
    if (count == 0 || count > kMaxFdsPerMessage)
    {
        detail = "bad chunk count";
        return FetchStatus::kProtocolError;
    }
    sockaddr_un addr{};
    socklen_t const addrLength = makeAddress(address, addr);
    if (addrLength == 0)
    {
        detail = "invalid socket address '" + address + "'";
        return FetchStatus::kConnectFailed;
    }
    int const socket = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (socket < 0)
    {
        detail = std::string("socket: ") + std::strerror(errno);
        return FetchStatus::kConnectFailed;
    }
    auto const deadline = Clock::now() + timeout;
    auto result = [&]() -> FetchStatus
    {
        // A Unix socket connects at once or not at all; EAGAIN means the server's backlog is full, so try again.
        while (::connect(socket, reinterpret_cast<sockaddr const*>(&addr), addrLength) != 0)
        {
            if (errno != EAGAIN && errno != EINTR)
            {
                detail = std::string("connect ") + address + ": " + std::strerror(errno);
                return FetchStatus::kConnectFailed;
            }
            if (cancelled && cancelled())
            {
                return FetchStatus::kCancelled;
            }
            if (Clock::now() >= deadline)
            {
                detail = "the handle server's backlog stayed full";
                return FetchStatus::kTimeout;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::uint32_t serverUid = 0;
        if (!peerUid(socket, serverUid) || serverUid != expectedUid)
        {
            detail = "server uid " + std::to_string(serverUid) + ", expected " + std::to_string(expectedUid);
            return FetchStatus::kUidMismatch;
        }
        FdRequest const request{kRequestMagic, count, regionBase, epoch, first, 0};
        if (::send(socket, &request, sizeof(request), MSG_NOSIGNAL) != static_cast<ssize_t>(sizeof(request)))
        {
            detail = std::string("send: ") + std::strerror(errno);
            return FetchStatus::kProtocolError;
        }
        if (auto const status = waitReady(socket, POLLIN, deadline, cancelled); status != FetchStatus::kOk)
        {
            detail = "no reply";
            return status;
        }
        FdReply reply{};
        iovec iov{&reply, sizeof(reply)};
        std::vector<char> control(CMSG_SPACE(sizeof(int) * kMaxFdsPerMessage), 0);
        msghdr message{};
        message.msg_iov = &iov;
        message.msg_iovlen = 1;
        message.msg_control = control.data();
        message.msg_controllen = control.size();
        ssize_t const received = ::recvmsg(socket, &message, MSG_CMSG_CLOEXEC);
        for (cmsghdr* header = CMSG_FIRSTHDR(&message); header != nullptr; header = CMSG_NXTHDR(&message, header))
        {
            if (header->cmsg_level == SOL_SOCKET && header->cmsg_type == SCM_RIGHTS)
            {
                std::size_t const n = (header->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                std::size_t const offset = fds.size();
                fds.resize(offset + n);
                std::memcpy(fds.data() + offset, CMSG_DATA(header), n * sizeof(int));
            }
        }
        if (received != static_cast<ssize_t>(sizeof(reply)) || reply.magic != kReplyMagic
            || (message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) != 0)
        {
            detail = "malformed or truncated reply";
            return FetchStatus::kProtocolError;
        }
        if (reply.accepted == 0)
        {
            detail.assign(reply.error, std::min<std::size_t>(reply.errorBytes, kMaxErrorBytes));
            return FetchStatus::kRejected;
        }
        if (reply.count != count || fds.size() != count)
        {
            detail = "expected " + std::to_string(count) + " descriptors, received " + std::to_string(fds.size());
            return FetchStatus::kProtocolError;
        }
        return FetchStatus::kOk;
    }();
    ::close(socket);
    if (result != FetchStatus::kOk)
    {
        closeAll(fds);
    }
    return result;
}

} // namespace tensorrt_llm::executor::kv_cache::direct
