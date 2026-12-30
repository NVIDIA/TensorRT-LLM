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
#include "tensorrt_llm/common/tllmException.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceMessage.h"

#include <gtest/gtest.h>
#include <zmq.hpp>

#include <chrono>
#include <future>
#include <memory>
#include <string>
#include <thread>

namespace b = tensorrt_llm::executor::kv_cache::bounce;

namespace
{
// The channel does not read message tokens.
constexpr b::ReceiveToken kReceiveToken{};
constexpr b::RequestToken kRequestToken{};

// recv with a few retries to absorb zmq connection-establishment latency.
bool recvRetry(b::ZmqControlChannel& ch, std::string& peer, std::string& blob, int totalMs)
{
    int waited = 0;
    while (waited < totalMs)
    {
        if (ch.recv(peer, blob, 100))
        {
            return true;
        }
        waited += 100;
    }
    return false;
}
} // namespace

TEST(ZmqControlChannel, BidirectionalMessagesOverTcp)
{
    b::ZmqControlChannel a("agentA");
    b::ZmqControlChannel bch("agentB");
    EXPECT_EQ(a.peerIpv6OptionForTest("agentB"), -1);
    a.addPeer("agentB", bch.localEndpoint());
    bch.addPeer("agentA", a.localEndpoint());
    EXPECT_EQ(a.peerIpv6OptionForTest("agentB"), 0);
    EXPECT_EQ(bch.peerIpv6OptionForTest("agentA"), 0);

    // A -> B : WANT(rid=42, chunk sizes [4096, 8192, 1024])
    a.sendTo("agentB",
        b::encodeWant(
            42, kReceiveToken, kRequestToken, std::vector<std::uint32_t>{4096, 8192, 1024}, a.localEndpoint()));
    std::string from, blob;
    ASSERT_TRUE(recvRetry(bch, from, blob, 4000)) << "B never received A's WANT";
    EXPECT_EQ(from, "agentA");
    b::BounceMsgHeader h{};
    ASSERT_TRUE(b::decodeHeader(blob, h));
    EXPECT_EQ(h.msgType, static_cast<std::uint16_t>(b::BounceMsgType::kWANT));
    EXPECT_EQ(h.requestId, 42u);
    std::vector<std::uint32_t> sizes;
    std::string ep;
    ASSERT_TRUE(b::decodeWant(blob, h, sizes, ep));
    EXPECT_EQ(sizes, (std::vector<std::uint32_t>{4096, 8192, 1024}));
    EXPECT_EQ(ep, a.localEndpoint());

    // B -> A : GRANT(rid=42, {region handle 3 @ 0x3000, len 4096}) -- {addr, len, devId, regionHandle}
    bch.sendTo("agentA", b::encodeGrant(42, kRequestToken, {{0x3000, 4096, 0, 3}}));
    ASSERT_TRUE(recvRetry(a, from, blob, 4000)) << "A never received B's GRANT";
    EXPECT_EQ(from, "agentB");
    ASSERT_TRUE(b::decodeHeader(blob, h));
    EXPECT_EQ(h.msgType, static_cast<std::uint16_t>(b::BounceMsgType::kGRANT));
    std::vector<b::BounceCreditEntry> credits;
    ASSERT_TRUE(b::decodeCredits(blob, h, credits));
    ASSERT_EQ(credits.size(), 1u);
    EXPECT_EQ(credits[0].regionHandle, 3u);
    EXPECT_EQ(credits[0].addr, 0x3000u);
}

TEST(ZmqControlChannel, AnotherConnectionCannotTakeOverAPeersConnection)
{
    b::ZmqControlChannel a("takeoverA");
    b::ZmqControlChannel peer("takeoverPeer");
    peer.addPeer("takeoverA", a.localEndpoint());
    std::string from, blob;
    peer.sendTo("takeoverA", "before");
    ASSERT_TRUE(recvRetry(a, from, blob, 4000)) << "A never received the peer's first message";

    // Connects with the peer's name as its routing id. A's ROUTER would hand the peer's connection over
    // (router_handover) to a connection presenting its routing id, but the peer's DEALER presents its
    // name plus a random suffix, so the bare name matches no connection.
    zmq::context_t ctx;
    zmq::socket_t impostor(ctx, zmq::socket_type::dealer);
    impostor.set(zmq::sockopt::routing_id, "takeoverPeer");
    impostor.set(zmq::sockopt::linger, 0);
    impostor.connect(a.localEndpoint());
    ASSERT_TRUE(impostor.send(zmq::str_buffer("impostor"), zmq::send_flags::none));
    ASSERT_TRUE(recvRetry(a, from, blob, 4000)) << "A never received the impostor's message";
    ASSERT_EQ(blob, "impostor");

    peer.sendTo("takeoverA", "after");
    ASSERT_TRUE(recvRetry(a, from, blob, 4000)) << "the impostor took the peer's connection over";
    EXPECT_EQ(from, "takeoverPeer");
    EXPECT_EQ(blob, "after");
}

// A peer learns the routing id of the DEALER connected to it, so it must not be able to present that
// routing id to another agent: each DEALER draws its own.
TEST(ZmqControlChannel, EachDealerPresentsItsOwnRoutingId)
{
    zmq::context_t ctx;
    zmq::socket_t router(ctx, zmq::socket_type::router);
    router.set(zmq::sockopt::rcvtimeo, 4000);
    router.bind("tcp://127.0.0.1:*");
    auto const endpoint = router.get(zmq::sockopt::last_endpoint);

    b::ZmqControlChannel a("agentA");
    auto const routingIdOfANewDealer = [&]
    {
        a.removePeer("peer");
        a.addPeer("peer", endpoint);
        a.sendTo("peer", "ping");
        zmq::message_t routingId;
        zmq::message_t body;
        EXPECT_TRUE(router.recv(routingId) && router.recv(body)) << "the router received nothing";
        return routingId.to_string();
    };
    auto const first = routingIdOfANewDealer();
    EXPECT_NE(first, routingIdOfANewDealer());
}

// A DEALER's routing id is the agent name plus a 33-byte suffix, and ZMQ caps routing ids at 255 bytes.
TEST(ZmqControlChannel, NameLeavesRoomForTheRoutingIdSuffix)
{
    constexpr std::size_t kLongestName = 255 - 33;
    EXPECT_ANY_THROW(b::ZmqControlChannel const tooLong{std::string(kLongestName + 1, 'n')});

    b::ZmqControlChannel longest(std::string(kLongestName, 'n'));
    b::ZmqControlChannel peer("longestNamePeer");
    longest.addPeer("longestNamePeer", peer.localEndpoint());
    longest.sendTo("longestNamePeer", "hello");
    std::string from, blob;
    ASSERT_TRUE(recvRetry(peer, from, blob, 4000)) << "the peer never received the message";
    EXPECT_EQ(from, std::string(kLongestName, 'n'));
}

TEST(ZmqControlChannel, RecvTimesOutWhenIdle)
{
    b::ZmqControlChannel a("idleA");
    std::string peer, blob;
    EXPECT_FALSE(a.recv(peer, blob, 50)); // nothing sent -> timeout, no spurious message
}

TEST(ZmqControlChannel, InvalidEndpointsThrow)
{
    b::ZmqControlChannel a("invalidEndpointA");
    EXPECT_ANY_THROW(a.addPeer("emptyPeer", ""));
    EXPECT_ANY_THROW(a.addPeer("malformedPeer", "not-a-zmq-endpoint"));

    b::ZmqControlChannel valid("validEndpointB");
    EXPECT_TRUE(a.addPeer("validPeer", valid.localEndpoint()));
}

TEST(ZmqControlChannel, ManyMessagesPreserveOrderAndContent)
{
    b::ZmqControlChannel a("ordA");
    b::ZmqControlChannel bch("ordB");
    a.addPeer("ordB", bch.localEndpoint());

    constexpr int kN = 50;
    for (int i = 0; i < kN; ++i)
    {
        a.sendTo("ordB",
            b::encodeAck(/*rid=*/static_cast<std::uint64_t>(i), kRequestToken, /*chunk=*/i, /*regionHandle=*/i));
    }
    // Per-peer FIFO: messages from a single DEALER arrive in order.
    for (int i = 0; i < kN; ++i)
    {
        std::string from, blob;
        ASSERT_TRUE(recvRetry(bch, from, blob, 4000)) << "missing msg " << i;
        b::BounceMsgHeader h{};
        ASSERT_TRUE(b::decodeHeader(blob, h));
        EXPECT_EQ(h.requestId, static_cast<std::uint64_t>(i));
        EXPECT_EQ(h.chunkIdx, static_cast<std::uint32_t>(i));
    }
}

TEST(ZmqControlChannel, SendToDoesNotBlockWhenPeerQueueFull)
{
    // sendTo() runs on the reactor IO thread (and under the dealer mutex that also gates submit()),
    // so it must NEVER block. Blast far more messages than any HWM/TCP buffer can hold to a peer that
    // never reads: a blocking send would wedge the caller forever (the reactor stall the design
    // forbids); the non-blocking send must drop and let the loop finish promptly.
    auto a = std::make_shared<b::ZmqControlChannel>("floodA");
    b::ZmqControlChannel bch("floodB"); // bound ROUTER, but we deliberately never recv() on it
    a->addPeer("floodB", bch.localEndpoint());

    std::promise<void> done;
    auto fut = done.get_future();
    // Capture `a` by value (shared_ptr) so that if the bug is present and this thread stays wedged in
    // sendTo when we give up and detach below, the channel outlives this scope (no use-after-free).
    std::thread flood(
        [a, &done]
        {
            for (int i = 0; i < 200000; ++i)
            {
                a->sendTo("floodB", b::encodeAck(static_cast<std::uint64_t>(i), kRequestToken, i, i));
            }
            done.set_value();
        });

    bool const finished = fut.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    EXPECT_TRUE(finished) << "sendTo blocked when the peer's queue filled (it must drop, not block)";
    if (finished)
    {
        flood.join();
    }
    else
    {
        flood.detach(); // bug present: leave the wedged thread; the shared_ptr keeps `a` alive
    }
}

TEST(ZmqControlChannel, BidirectionalMessagesOverIPv6)
{
    // Binding an IPv6 endpoint requires ZMQ_IPV6 on the ROUTER, and connecting to one requires it on
    // the DEALER (both off by default). Bind the IPv6 loopback; skip cleanly where IPv6 is unavailable.
    std::unique_ptr<b::ZmqControlChannel> a;
    std::unique_ptr<b::ZmqControlChannel> bch;
    try
    {
        a = std::make_unique<b::ZmqControlChannel>("v6A", "tcp://[::1]:*");
        bch = std::make_unique<b::ZmqControlChannel>("v6B", "tcp://[::1]:*");
    }
    catch (zmq::error_t const& e)
    {
        GTEST_SKIP() << "IPv6 unavailable: " << e.what();
    }
    // The bound endpoint must be IPv6 (bracketed) — proves the IPv6 bind actually took.
    ASSERT_NE(a->localEndpoint().find('['), std::string::npos) << "expected IPv6 endpoint, got " << a->localEndpoint();
    a->addPeer("v6B", bch->localEndpoint());
    EXPECT_EQ(a->peerIpv6OptionForTest("v6B"), 1);

    a->sendTo(
        "v6B", b::encodeWant(7, kReceiveToken, kRequestToken, std::vector<std::uint32_t>{2048}, a->localEndpoint()));
    std::string from, blob;
    ASSERT_TRUE(recvRetry(*bch, from, blob, 4000)) << "B never received A's WANT over IPv6";
    EXPECT_EQ(from, "v6A");
    b::BounceMsgHeader h{};
    ASSERT_TRUE(b::decodeHeader(blob, h));
    std::vector<std::uint32_t> sizes;
    std::string ep;
    ASSERT_TRUE(b::decodeWant(blob, h, sizes, ep));
    EXPECT_EQ(sizes, (std::vector<std::uint32_t>{2048}));
    EXPECT_EQ(ep, a->localEndpoint());
}

TEST(ZmqControlChannel, IPv4DealerLeavesIpv6DisabledAndCommunicates)
{
    b::ZmqControlChannel a("v4A", "tcp://127.0.0.1:*");
    b::ZmqControlChannel bch("v4B", "tcp://127.0.0.1:*");
    ASSERT_EQ(bch.localEndpoint().find('['), std::string::npos)
        << "expected IPv4 endpoint, got " << bch.localEndpoint();
    ASSERT_TRUE(a.addPeer("v4B", bch.localEndpoint()));
    EXPECT_EQ(a.peerIpv6OptionForTest("v4B"), 0);

    a.sendTo(
        "v4B", b::encodeWant(99, kReceiveToken, kRequestToken, std::vector<std::uint32_t>{1024}, a.localEndpoint()));
    std::string from, blob;
    ASSERT_TRUE(recvRetry(bch, from, blob, 4000)) << "B never received A's WANT over IPv4";
    EXPECT_EQ(from, "v4A");
    b::BounceMsgHeader h{};
    ASSERT_TRUE(b::decodeHeader(blob, h));
    EXPECT_EQ(h.msgType, static_cast<std::uint16_t>(b::BounceMsgType::kWANT));
    EXPECT_EQ(h.requestId, 99u);
}

TEST(ZmqControlChannel, BracketedIPv6EndpointDetection)
{
    b::ZmqControlChannel ch("bracketA");
    EXPECT_THROW(ch.addPeer("missingClose", "tcp://[::1"), tensorrt_llm::common::TllmException);
    EXPECT_THROW(ch.addPeer("missingPort", "tcp://[::1]"), tensorrt_llm::common::TllmException);
    EXPECT_THROW(ch.addPeer("emptyAddr", "tcp://[]:1234"), tensorrt_llm::common::TllmException);
    EXPECT_THROW(ch.addPeer("emptyPort", "tcp://[::1]:"), tensorrt_llm::common::TllmException);
    EXPECT_THROW(ch.addPeer("zeroPort", "tcp://[::1]:0"), tensorrt_llm::common::TllmException);
    EXPECT_THROW(ch.addPeer("overflowPort", "tcp://[::1]:65536"), tensorrt_llm::common::TllmException);
    EXPECT_THROW(ch.addPeer("alphaPort", "tcp://[::1]:abc"), tensorrt_llm::common::TllmException);
    EXPECT_THROW(ch.addPeer("trailingJunk", "tcp://[::1]:1234x"), tensorrt_llm::common::TllmException);
    EXPECT_THROW(ch.addPeer("strayBracket", "tcp://127.0.0.1:1234["), tensorrt_llm::common::TllmException);
    EXPECT_EQ(ch.peerIpv6OptionForTest("missingClose"), -1);

    // Valid IPv4 peer still connects cleanly with ZMQ_IPV6=0 after malformed attempts.
    b::ZmqControlChannel v4Peer("bracketV4Peer", "tcp://127.0.0.1:*");
    ASSERT_TRUE(ch.addPeer("bracketV4Peer", v4Peer.localEndpoint()));
    EXPECT_EQ(ch.peerIpv6OptionForTest("bracketV4Peer"), 0);
    ch.sendTo("bracketV4Peer", b::encodeAck(1, kRequestToken, 0, 0));
    std::string from, blob;
    ASSERT_TRUE(recvRetry(v4Peer, from, blob, 4000));
    EXPECT_EQ(from, "bracketA");

    // Hostname endpoints keep dual-stack ZMQ_IPV6 == 1 so AAAA-only hostnames remain resolvable,
    // whereas numeric IPv4 endpoints disable ZMQ_IPV6 to avoid ::ffff:x.x.x.x AF_INET6 connects.
    EXPECT_TRUE(ch.addPeer("hostnamePeer", "tcp://localhost:12345"));
    EXPECT_EQ(ch.peerIpv6OptionForTest("hostnamePeer"), 1);
}
