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

#include <algorithm>
#include <array>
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

using Clock = std::chrono::steady_clock;

//! The server closes a connection that sends nothing for this long, so a stalled client cannot hold it. A reply that
//! the server cannot send in this time also closes the connection.
constexpr std::chrono::milliseconds kServerTimeout{2000};
constexpr std::chrono::milliseconds kClientTimeout{5000};
constexpr std::size_t kControlBytes = CMSG_SPACE(sizeof(int) * kMaxFdsPerFetch);
constexpr std::size_t kProofBytes = std::tuple_size_v<ExportSecret> / 2;

using Proof = std::array<std::uint8_t, kProofBytes>;

//! The message of a client: the first half of the secret, then the request.
struct RequestMessage
{
    Proof proof;
    FdRequest request;
};

//! The reply of the server: the second half of the secret and the count of the file descriptors, which travel with
//! it. A count of 0 refuses the request.
struct ReplyMessage
{
    Proof proof;
    std::uint32_t count;
};

Proof clientProof(ExportSecret const& secret)
{
    Proof proof{};
    std::copy_n(secret.begin(), kProofBytes, proof.begin());
    return proof;
}

Proof serverProof(ExportSecret const& secret)
{
    Proof proof{};
    std::copy_n(secret.begin() + kProofBytes, kProofBytes, proof.begin());
    return proof;
}

//! Compares every byte, so the time does not tell where the proofs differ.
bool sameProof(Proof const& a, Proof const& b)
{
    std::uint8_t difference = 0;
    for (std::size_t i = 0; i < kProofBytes; ++i)
    {
        difference |= a[i] ^ b[i];
    }
    return difference == 0;
}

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

//! Runs the blocking call `call` on `socket` with a timeout that ends at `deadline`. Returns the result of the call, or
//! -1 after the deadline.
template <typename Call>
ssize_t callBefore(int socket, Clock::time_point deadline, Call const& call)
{
    auto const left = std::chrono::ceil<std::chrono::microseconds>(deadline - Clock::now()).count();
    if (left <= 0)
    {
        return -1;
    }
    timeval const timeout{static_cast<time_t>(left / 1000000), static_cast<suseconds_t>(left % 1000000)};
    (void) ::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    (void) ::setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    return call();
}

void closeAll(std::vector<int>& fds)
{
    for (int fd : fds)
    {
        ::close(fd);
    }
    fds.clear();
}

void sendReply(int connection, Clock::time_point deadline, ExportSecret const& secret, std::vector<int> const& fds)
{
    ReplyMessage message{serverProof(secret), static_cast<std::uint32_t>(fds.size())};
    iovec data{&message, sizeof(message)};
    alignas(cmsghdr) char control[kControlBytes] = {};
    msghdr header{};
    header.msg_iov = &data;
    header.msg_iovlen = 1;
    if (message.count > 0)
    {
        header.msg_control = control;
        header.msg_controllen = CMSG_SPACE(sizeof(int) * message.count);
        cmsghdr* rights = CMSG_FIRSTHDR(&header);
        rights->cmsg_level = SOL_SOCKET;
        rights->cmsg_type = SCM_RIGHTS;
        rights->cmsg_len = CMSG_LEN(sizeof(int) * message.count);
        std::memcpy(CMSG_DATA(rights), fds.data(), sizeof(int) * message.count);
    }
    (void) callBefore(connection, deadline, [&] { return ::sendmsg(connection, &header, MSG_NOSIGNAL); });
}

} // namespace

std::unique_ptr<HandleServer> HandleServer::start(
    std::uint64_t exporterId, ExportSecret const& secret, Exporter exporter, std::string& error)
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
    std::unique_ptr<HandleServer> server;
    try
    {
        server.reset(new HandleServer(listenFd, secret, std::move(exporter)));
        server->mThread = std::thread([raw = server.get()] { raw->serve(); });
    }
    catch (std::exception const& e)
    {
        // A server that exists closes the socket.
        if (!server)
        {
            ::close(listenFd);
        }
        error = std::string("starting the server failed: ") + e.what();
        return nullptr;
    }
    return server;
}

HandleServer::HandleServer(int listenFd, ExportSecret const& secret, Exporter exporter)
    : mListenFd{listenFd}
    , mSecret{secret}
    , mExporter{std::move(exporter)}
{
}

HandleServer::~HandleServer()
{
    // shutdown() makes the blocked accept4() of the thread fail with EINVAL, which ends the thread.
    (void) ::shutdown(mListenFd, SHUT_RDWR);
    if (mThread.joinable())
    {
        mThread.join();
    }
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
        auto const requestDeadline = Clock::now() + kServerTimeout;
        RequestMessage message{};
        std::vector<int> fds;
        // A client without the secret gets no reply, so it does not learn the proof of the server.
        if (peerIsThisUser(connection)
            && callBefore(connection, requestDeadline, [&] { return ::recv(connection, &message, sizeof(message), 0); })
                == static_cast<ssize_t>(sizeof(message))
            && sameProof(message.proof, clientProof(mSecret)) && message.request.count > 0
            && message.request.count <= kMaxFdsPerFetch)
        {
            try
            {
                fds = mExporter(message.request);
            }
            catch (std::exception const&)
            {
                // The empty reply refuses the request.
            }
            // The export can take long, so the reply has a deadline of its own.
            sendReply(connection, Clock::now() + kServerTimeout, mSecret, fds);
        }
        closeAll(fds);
        ::close(connection);
    }
}

bool fetchFds(std::uint64_t exporterId, ExportSecret const& secret, FdRequest const& request, std::vector<int>& fds)
{
    fds.clear();
    // The control buffer cannot hold more file descriptors than this. Thus the copy of the received file descriptors
    // into `fds` does not allocate, and each one gets an owner.
    fds.reserve(kControlBytes / sizeof(int));
    sockaddr_un address{};
    socklen_t const length = socketAddress(exporterId, address);
    int const socket = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (socket < 0)
    {
        return false;
    }
    auto const deadline = Clock::now() + kClientTimeout;
    RequestMessage const sent{clientProof(secret), request};
    ReplyMessage reply{};
    iovec data{&reply, sizeof(reply)};
    alignas(cmsghdr) char control[kControlBytes] = {};
    msghdr message{};
    message.msg_iov = &data;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    bool const requested = callBefore(socket, deadline,
                               [&] { return ::connect(socket, reinterpret_cast<sockaddr const*>(&address), length); })
            == 0
        && peerIsThisUser(socket)
        && callBefore(socket, deadline, [&] { return ::send(socket, &sent, sizeof(sent), MSG_NOSIGNAL); })
            == static_cast<ssize_t>(sizeof(sent));
    ssize_t const received
        = requested ? callBefore(socket, deadline, [&] { return ::recvmsg(socket, &message, MSG_CMSG_CLOEXEC); }) : -1;
    ::close(socket);
    // Take every received file descriptor first, so that each one is closed when the reply is not valid.
    for (cmsghdr* header = received >= 0 ? CMSG_FIRSTHDR(&message) : nullptr; header != nullptr;
         header = CMSG_NXTHDR(&message, header))
    {
        if (header->cmsg_level == SOL_SOCKET && header->cmsg_type == SCM_RIGHTS)
        {
            std::size_t const count = (header->cmsg_len - CMSG_LEN(0)) / sizeof(int);
            std::size_t const offset = fds.size();
            fds.resize(offset + count);
            std::memcpy(fds.data() + offset, CMSG_DATA(header), count * sizeof(int));
        }
    }
    if (received != static_cast<ssize_t>(sizeof(reply)) || !sameProof(reply.proof, serverProof(secret))
        || reply.count != request.count || fds.size() != reply.count || (message.msg_flags & MSG_CTRUNC) != 0)
    {
        closeAll(fds);
        return false;
    }
    return true;
}

} // namespace tensorrt_llm::executor::kv_cache::direct
