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

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>

namespace tensorrt_llm::executor::kv_cache::direct
{
namespace
{

//! The server closes a connection that sends nothing for this long, so a stalled client cannot hold it.
constexpr int kServerTimeoutMs = 2000;
constexpr int kClientTimeoutMs = 5000;
constexpr std::size_t kControlBytes = CMSG_SPACE(sizeof(int) * kMaxFdsPerFetch);

socklen_t socketAddress(std::uint64_t exporterId, sockaddr_un& address)
{
    address = sockaddr_un{};
    address.sun_family = AF_UNIX;
    // The leading NUL byte puts the name in the abstract namespace: it needs no file and goes away with the socket.
    int const length = std::snprintf(address.sun_path + 1, sizeof(address.sun_path) - 1, "trtllm-dpc-%016llx",
        static_cast<unsigned long long>(exporterId));
    return static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + length);
}

bool peerIsThisUser(int socket)
{
    ucred credentials{};
    socklen_t length = sizeof(credentials);
    return ::getsockopt(socket, SOL_SOCKET, SO_PEERCRED, &credentials, &length) == 0 && credentials.uid == ::geteuid();
}

void setTimeouts(int socket, int milliseconds)
{
    timeval const timeout{milliseconds / 1000, (milliseconds % 1000) * 1000};
    (void) ::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    (void) ::setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
}

void closeAll(std::vector<int>& fds)
{
    for (int fd : fds)
    {
        ::close(fd);
    }
    fds.clear();
}

//! A reply is the count of the file descriptors, which travel with it. A count of 0 refuses the request.
void reply(int connection, std::vector<int> const& fds)
{
    auto count = static_cast<std::uint32_t>(fds.size());
    iovec data{&count, sizeof(count)};
    alignas(cmsghdr) char control[kControlBytes] = {};
    msghdr message{};
    message.msg_iov = &data;
    message.msg_iovlen = 1;
    if (count > 0)
    {
        message.msg_control = control;
        message.msg_controllen = CMSG_SPACE(sizeof(int) * count);
        cmsghdr* header = CMSG_FIRSTHDR(&message);
        header->cmsg_level = SOL_SOCKET;
        header->cmsg_type = SCM_RIGHTS;
        header->cmsg_len = CMSG_LEN(sizeof(int) * count);
        std::memcpy(CMSG_DATA(header), fds.data(), sizeof(int) * count);
    }
    (void) ::sendmsg(connection, &message, MSG_NOSIGNAL);
}

} // namespace

std::unique_ptr<HandleServer> HandleServer::start(std::uint64_t exporterId, Exporter exporter, std::string& error)
{
    sockaddr_un address{};
    socklen_t const length = socketAddress(exporterId, address);
    int const listenFd = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (listenFd < 0 || ::bind(listenFd, reinterpret_cast<sockaddr const*>(&address), length) != 0
        || ::listen(listenFd, SOMAXCONN) != 0)
    {
        error = std::string("socket setup failed: ") + std::strerror(errno);
        if (listenFd >= 0)
        {
            ::close(listenFd);
        }
        return nullptr;
    }
    std::unique_ptr<HandleServer> server(new HandleServer(listenFd, std::move(exporter)));
    server->mThread = std::thread([raw = server.get()] { raw->serve(); });
    return server;
}

HandleServer::HandleServer(int listenFd, Exporter exporter)
    : mListenFd{listenFd}
    , mExporter{std::move(exporter)}
{
}

HandleServer::~HandleServer()
{
    // shutdown() makes the blocked accept4() of the thread fail with EINVAL, which ends the thread.
    (void) ::shutdown(mListenFd, SHUT_RDWR);
    mThread.join();
    ::close(mListenFd);
}

void HandleServer::serve()
{
    while (true)
    {
        int const connection = ::accept4(mListenFd, nullptr, nullptr, SOCK_CLOEXEC);
        if (connection < 0)
        {
            if (errno == EINVAL)
            {
                return;
            }
            // For example EMFILE: wait a little, because the listen socket stays readable.
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        std::vector<int> fds;
        FdRequest request{};
        setTimeouts(connection, kServerTimeoutMs);
        if (peerIsThisUser(connection)
            && ::recv(connection, &request, sizeof(request), 0) == static_cast<ssize_t>(sizeof(request))
            && request.count > 0 && request.count <= kMaxFdsPerFetch)
        {
            try
            {
                fds = mExporter(request);
            }
            catch (std::exception const&)
            {
                // The empty reply refuses the request.
            }
            reply(connection, fds);
        }
        closeAll(fds);
        ::close(connection);
    }
}

bool fetchFds(std::uint64_t exporterId, FdRequest const& request, std::vector<int>& fds)
{
    fds.clear();
    sockaddr_un address{};
    socklen_t const length = socketAddress(exporterId, address);
    int const socket = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (socket < 0)
    {
        return false;
    }
    setTimeouts(socket, kClientTimeoutMs);
    std::uint32_t count = 0;
    iovec data{&count, sizeof(count)};
    alignas(cmsghdr) char control[kControlBytes] = {};
    msghdr message{};
    message.msg_iov = &data;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    bool const replied = ::connect(socket, reinterpret_cast<sockaddr const*>(&address), length) == 0
        && peerIsThisUser(socket)
        && ::send(socket, &request, sizeof(request), MSG_NOSIGNAL) == static_cast<ssize_t>(sizeof(request))
        && ::recvmsg(socket, &message, MSG_CMSG_CLOEXEC) == static_cast<ssize_t>(sizeof(count));
    ::close(socket);
    for (cmsghdr* header = replied ? CMSG_FIRSTHDR(&message) : nullptr; header != nullptr;
         header = CMSG_NXTHDR(&message, header))
    {
        if (header->cmsg_level == SOL_SOCKET && header->cmsg_type == SCM_RIGHTS)
        {
            std::size_t const received = (header->cmsg_len - CMSG_LEN(0)) / sizeof(int);
            std::size_t const offset = fds.size();
            fds.resize(offset + received);
            std::memcpy(fds.data() + offset, CMSG_DATA(header), received * sizeof(int));
        }
    }
    if (!replied || count != request.count || fds.size() != count || (message.msg_flags & MSG_CTRUNC) != 0)
    {
        closeAll(fds);
        return false;
    }
    return true;
}

} // namespace tensorrt_llm::executor::kv_cache::direct
