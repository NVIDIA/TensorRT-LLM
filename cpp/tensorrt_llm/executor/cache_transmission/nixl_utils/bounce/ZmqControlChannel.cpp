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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/ZmqControlChannel.h"

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceNvtx.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceToken.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/common/tllmException.h"

#include <arpa/inet.h>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <utility>

namespace tensorrt_llm::executor::kv_cache::bounce
{

namespace
{
// Per-peer outbound queue cap (messages). With the non-blocking send in sendTo(), hitting this cap
// DROPS the message instead of blocking the caller. Control messages are tiny (tens to a few hundred
// bytes), so this bounds a stalled peer's queue to a few MB while sitting far above any legitimate
// in-flight burst (per-request chunk cap times concurrent flows), so drops indicate peer stall.
constexpr int kSendHwm = 1 << 16;

// Ends the agent name in a DEALER's routing id; the hex suffix after it never contains it.
constexpr char kRoutingIdSeparator = '\x1e';

// What dealerRoutingId appends to the agent name: the separator and two hex digits per random byte.
constexpr std::size_t kRoutingIdSuffixBytes = 1 + 2 * std::tuple_size_v<TokenBytes>;

// ZMQ refuses a longer routing id.
constexpr std::size_t kMaxRoutingIdBytes = 255;

// `selfName`, the separator and 32 random hex digits. A ROUTER gives a routing id that is already
// connected to the newest connection presenting it (router_handover), so the suffix keeps anyone who
// cannot observe a DEALER's connection from taking it over. Each DEALER draws its own suffix, because
// the peer it connects to learns it.
std::string dealerRoutingId(std::string const& selfName)
{
    TokenBytes suffix;
    fillRandom(suffix);
    constexpr std::string_view kHexDigits = "0123456789abcdef";
    std::string routingId = selfName + kRoutingIdSeparator;
    for (auto const byte : suffix)
    {
        routingId += kHexDigits[byte >> 4];
        routingId += kHexDigits[byte & 0xF];
    }
    return routingId;
}

// The agent name in a routing id: everything before its last separator, or all of it when it has none.
std::string_view peerName(std::string_view routingId)
{
    return routingId.substr(0, routingId.rfind(kRoutingIdSeparator));
}

// Validate a bracketed IPv6 TCP endpoint of the form "tcp://[<addr>]:<port>" where <addr> is
// non-empty and free of nested brackets, and <port> is a decimal TCP port in [1, 65535].
bool isValidBracketedTcpEndpoint(std::string_view endpoint) noexcept
{
    constexpr std::string_view kTcpPrefix = "tcp://[";
    if (!endpoint.starts_with(kTcpPrefix))
    {
        return false;
    }
    auto const closeBracket = endpoint.find(']', kTcpPrefix.size());
    if (closeBracket == std::string_view::npos || closeBracket == kTcpPrefix.size())
    {
        return false;
    }
    if (endpoint.substr(kTcpPrefix.size(), closeBracket - kTcpPrefix.size()).find('[') != std::string_view::npos)
    {
        return false;
    }
    if (closeBracket + 2 > endpoint.size() || endpoint[closeBracket + 1] != ':')
    {
        return false;
    }
    auto const port = endpoint.substr(closeBracket + 2);
    if (port.empty() || port.size() > 5)
    {
        return false;
    }
    std::uint32_t portNum = 0;
    for (char const c : port)
    {
        if (!std::isdigit(static_cast<unsigned char>(c)))
        {
            return false;
        }
        portNum = portNum * 10u + static_cast<std::uint32_t>(c - '0');
    }
    return portNum >= 1u && portNum <= 65535u;
}

// Return true when `endpoint` is a numeric IPv4 TCP endpoint ("tcp://<a.b.c.d>:<port>").
bool isNumericIpv4TcpEndpoint(std::string_view endpoint) noexcept
{
    constexpr std::string_view kTcpPrefix = "tcp://";
    if (!endpoint.starts_with(kTcpPrefix))
    {
        return false;
    }
    auto const rest = endpoint.substr(kTcpPrefix.size());
    auto const colon = rest.rfind(':');
    if (colon == std::string_view::npos || colon == 0 || colon + 1 >= rest.size())
    {
        return false;
    }
    auto const host = rest.substr(0, colon);
    if (host.size() >= INET_ADDRSTRLEN || host.find('\0') != std::string_view::npos)
    {
        return false;
    }
    char buf[INET_ADDRSTRLEN]{};
    std::memcpy(buf, host.data(), host.size());
    in_addr addr{};
    return ::inet_pton(AF_INET, buf, &addr) == 1;
}
} // namespace

ZmqControlChannel::ZmqControlChannel(std::string selfName, std::string const& bindAddr, std::size_t maxMsgBytes)
    : mSelfName(std::move(selfName))
    , mCtx(/*io_threads=*/1)
    , mRouter(mCtx, zmq::socket_type::router)
{
    TLLM_CHECK_WITH_INFO(mSelfName.size() <= kMaxRoutingIdBytes - kRoutingIdSuffixBytes,
        "ZmqControlChannel: the agent name has %zu bytes, but a DEALER routing id, the name plus %zu bytes, "
        "must fit in %zu bytes",
        mSelfName.size(), kRoutingIdSuffixBytes, kMaxRoutingIdBytes);
    // Identify ourselves to peers' ROUTERs and fail fast rather than queue forever if a peer
    // is unreachable (ROUTER drops messages to unknown/again-full peers by default).
    mRouter.set(zmq::sockopt::routing_id, mSelfName);
    mRouter.set(zmq::sockopt::linger, 0);
    // A DEALER that reconnects after its connection dropped presents the same routing id while this
    // ROUTER may still hold the old connection. Without handover the ROUTER rejects the new connection
    // and silently drops its messages until request timeout; with it, the new connection takes over.
    // Others cannot guess a DEALER's routing id (see dealerRoutingId).
    mRouter.set(zmq::sockopt::router_handover, 1);
    // Bounds what anyone who can connect can make the ROUTER buffer (the channel authenticates
    // nothing, see the trust model in the header): it never buffers a frame larger than the owner's
    // cap, which is sized above the largest legitimate DATA message.
    mRouter.set(zmq::sockopt::maxmsgsize, static_cast<int64_t>(maxMsgBytes));
    // zmq disables IPv6 on a socket by default, so binding an IPv6 address would fail. Enable it when
    // the bind address is IPv6 (brackets, e.g. "tcp://[::1]:*"). Mirrors ucx_utils. (Default ctor arg
    // is the IPv4 loopback, so tests are unaffected.)
    if (bindAddr.find('[') != std::string::npos)
    {
        mRouter.set(zmq::sockopt::ipv6, 1);
    }
    mRouter.bind(bindAddr);
    mEndpoint = mRouter.get(zmq::sockopt::last_endpoint);
}

ZmqControlChannel::~ZmqControlChannel() = default;

std::string ZmqControlChannel::localEndpoint() const
{
    return mEndpoint;
}

bool ZmqControlChannel::addPeer(std::string const& peer, std::string const& endpoint)
{
    std::lock_guard<std::mutex> lk(mMu);
    if (mDealers.find(peer) != mDealers.end())
    {
        return true; // idempotent
    }
    if (endpoint.empty())
    {
        TLLM_THROW("ZmqControlChannel(%s): peer %s requires a non-empty endpoint", mSelfName.c_str(), peer.c_str());
    }
    bool const hasBracket = endpoint.find('[') != std::string::npos || endpoint.find(']') != std::string::npos;
    bool const isIpv6Endpoint = isValidBracketedTcpEndpoint(endpoint);
    if (hasBracket && !isIpv6Endpoint)
    {
        TLLM_THROW("ZmqControlChannel(%s): peer %s has an invalid bracketed IPv6 endpoint: %s", mSelfName.c_str(),
            peer.c_str(), endpoint.c_str());
    }
    try
    {
        zmq::socket_t dealer(mCtx, zmq::socket_type::dealer);
        dealer.set(zmq::sockopt::routing_id, dealerRoutingId(mSelfName)); // the peer's recv() reports our name
        dealer.set(zmq::sockopt::linger, 0);
        dealer.set(zmq::sockopt::sndhwm, kSendHwm); // bound the queue; full -> sendTo drops (never blocks)
        // Keep numeric IPv4 TCP DEALERs IPv4-only so hosts without AF_INET6 or IPv4-mapped IPv6
        // routing can connect to IPv4 peer ROUTERs. Enable ZMQ_IPV6 for bracketed IPv6 literals and
        // TCP hostnames so ZeroMQ resolves AAAA records without blocking the reactor on DNS.
        bool const isTcpEndpoint = endpoint.starts_with("tcp://");
        if (isIpv6Endpoint || (isTcpEndpoint && !isNumericIpv4TcpEndpoint(endpoint)))
        {
            dealer.set(zmq::sockopt::ipv6, 1);
        }
        dealer.connect(endpoint);
        mDealers.emplace(peer, std::move(dealer));
        return true;
    }
    catch (zmq::error_t const& e)
    {
        TLLM_THROW(
            "ZmqControlChannel(%s): peer %s has an invalid endpoint: %s", mSelfName.c_str(), peer.c_str(), e.what());
    }
}

int ZmqControlChannel::peerIpv6OptionForTest(std::string const& peer) const
{
    std::lock_guard<std::mutex> lk(mMu);
    auto it = mDealers.find(peer);
    if (it == mDealers.end())
    {
        return -1;
    }
    return it->second.get(zmq::sockopt::ipv6);
}

void ZmqControlChannel::removePeer(std::string const& peer)
{
    std::lock_guard<std::mutex> lk(mMu);
    // Erasing closes the DEALER (linger=0 -> no block on close); idempotent if `peer` is unknown.
    // sendTo() holds mMu while looking up the dealer, so the close can never race a concurrent send.
    mDealers.erase(peer);
}

void ZmqControlChannel::sendTo(std::string const& peer, std::string const& blob)
{
    // Starts BEFORE the lock: exposes cross-thread contention (IO thread vs scatter-worker ACKs)
    // plus the message copy + enqueue cost. Large spans here mean the control channel itself is
    // the bottleneck (message too big, or a stalled peer backing up the DEALER queue).
    BounceNvtxScope sendScope(kNvtxZmqSend, "zmqSend bytes=%zu", blob.size());
    std::lock_guard<std::mutex> lk(mMu);
    auto it = mDealers.find(peer);
    if (it == mDealers.end())
    {
        TLLM_LOG_WARNING(
            "ZmqControlChannel(%s): sendTo unknown peer %s (call addPeer first)", mSelfName.c_str(), peer.c_str());
        return;
    }
    zmq::message_t msg(blob.data(), blob.size());
    try
    {
        // DEALER -> peer ROUTER; the peer receives [our routing id, blob]. NON-BLOCKING: this runs on
        // the IO thread (and under mMu, which also gates submit()), so a blocking send to a stalled /
        // unreachable peer whose queue is full (kSendHwm + TCP buffers) would wedge the whole reactor
        // — exactly the hang the design forbids. With dontwait a full queue returns an empty result
        // (EAGAIN) instead; we DROP the message. A dropped control message degrades the affected
        // request to a request-timeout FAILURE rather than blocking this thread.
        auto const sent = it->second.send(msg, zmq::send_flags::dontwait);
        if (!sent.has_value())
        {
            TLLM_LOG_WARNING("ZmqControlChannel(%s): send to %s dropped (queue full / peer stalled)", mSelfName.c_str(),
                peer.c_str());
        }
    }
    catch (zmq::error_t const& e)
    {
        TLLM_LOG_WARNING("ZmqControlChannel(%s): send to %s failed: %s", mSelfName.c_str(), peer.c_str(), e.what());
    }
}

bool ZmqControlChannel::recv(std::string& outPeer, std::string& outBlob, int timeoutMs)
{
    std::array<zmq::pollitem_t, 1> items{{{mRouter.handle(), 0, ZMQ_POLLIN, 0}}};
    zmq::poll(items.data(), items.size(), std::chrono::milliseconds(timeoutMs));
    if ((items[0].revents & ZMQ_POLLIN) == 0)
    {
        return false;
    }
    // A DEALER->ROUTER message arrives as [identity, body]. The span excludes the poll wait above
    // (that's idle time, not work): it measures the frame reads + the blob copy out to the caller.
    BounceNvtxScope recvScope(kNvtxZmqRecv, "zmqRecv");
    zmq::message_t idFrame;
    auto r1 = mRouter.recv(idFrame, zmq::recv_flags::none);
    if (!r1.has_value())
    {
        return false;
    }
    zmq::message_t bodyFrame;
    auto r2 = mRouter.recv(bodyFrame, zmq::recv_flags::none);
    if (!r2.has_value())
    {
        return false;
    }
    outPeer = peerName(std::string_view(static_cast<char const*>(idFrame.data()), idFrame.size()));
    outBlob.assign(static_cast<char const*>(bodyFrame.data()), bodyFrame.size());
    // A well-formed message is exactly [identity, body]. If a malformed peer sent extra frames,
    // drain them so they don't desync the NEXT recv() (which would then read this message's leftover
    // frame as an identity). We accept [identity, body] and discard any trailing parts.
    while (bodyFrame.more())
    {
        zmq::message_t extra;
        auto re = mRouter.recv(extra, zmq::recv_flags::none);
        if (!re.has_value())
        {
            break;
        }
        bodyFrame.swap(extra); // advance the "more" flag to the just-read frame
    }
    return true;
}

} // namespace tensorrt_llm::executor::kv_cache::bounce
