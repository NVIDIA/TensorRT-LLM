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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceToken.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::bounce
{

/// Bounce v2 control-plane wire format. Carried over the ControlChannel (zmq by default).
/// Pure encode/decode — no IO — so it is fully unit-testable. NOTE: this is NOT the NIXL
/// notifMsg (v2 does not use notifMsg at all); it is our own message set.
///
/// ENDIANNESS: fields are memcpy'd raw (host byte order), so this assumes both peers are
/// little-endian — true for all NVIDIA GPU hosts (x86_64 / aarch64 LE). It is NOT a portable
/// cross-endian format; if a big-endian peer is ever introduced, add explicit byte-order
/// normalization here. `decodeHeader` validates magic + version + payload length; `dispatch`
/// treats any unknown `msgType` as a no-op (default branch), so a bogus type can't misroute.
enum class BounceMsgType : std::uint16_t
{
    kWANT = 1,      // sender -> receiver: per-chunk byte sizes[] for requestId (empty list cancels)
    kGRANT = 2,     // receiver -> sender: credits[] for requestId
    kDATA = 3,      // sender -> receiver: region written; VRAM scatter entries[] (after getXferStatus SUCCESS)
    kACK = 4,       // receiver -> sender: chunk scattered; region freed
    kNACK = 5,      // receiver -> sender: chunk/request cannot be completed; sender fails the request
    kDRAIN_ACK = 6, // receiver -> sender: a cancelled flow can no longer scatter
    kDATA_DRAM = 7, // sender -> receiver: region written; verified DEVICEMAP DRAM scatter entries[]
};

#pragma pack(push, 1)

/// Fixed 72-byte header prefixing every message. Field meaning is per-type (documented at each
/// encode function); unused fields are 0.
/// The receive and request tokens authorize the message; see 'Authorization' in BounceTransport.h.
struct BounceMsgHeader
{
    std::uint32_t magic;     // kMagic
    std::uint16_t version;   // kBounceVersion
    std::uint16_t msgType;   // BounceMsgType
    std::uint64_t requestId; // WANT/GRANT/DATA/ACK
    std::uint64_t
        regionHandle; // DATA/ACK: the arena region offset of this chunk; 0 elsewhere (64-bit -> arena may exceed 4 GiB)
    std::uint32_t chunkIdx;     // DATA/ACK
    std::uint32_t numChunks;    // DATA/ACK
    std::uint32_t count;        // number of trailing entries (credits / chunk sizes / scatter)
    std::uint32_t payloadBytes; // bytes of trailing payload
    ReceiveToken receiveToken;  // WANT/DATA/cancel: the receiver's receive token; zero elsewhere
    RequestToken requestToken;  // every message: the token of the request it belongs to
};

/// Credit = permission to RDMA-write one chunk into a receiver arena allocation. `addr` is its
/// absolute remote address, `len` is the chunk's packed transfer length (the backing buddy block may
/// be larger), `devId` is the RECEIVER's GPU, and `regionHandle` is the receiver arena offset that
/// the sender echoes in DATA so the receiver can locate and release the allocation.
struct BounceCreditEntry
{
    std::uint64_t addr;
    std::uint32_t len;
    std::uint32_t devId;
    std::uint64_t regionHandle; // 64-bit (was 32-bit + pad) -> arena offsets may exceed 4 GiB
};

/// One scatter RUN inside a DATA message: `count` equal pieces of `pieceSize` bytes; piece p copies
///   region[bounceOffset + p*bounceStride .. +pieceSize)  ->  dstAddr + p*dstStride.
/// count==1 is a single plain extent (strides unused, 0). Runs compress BOTH dst layouts a KV
/// transfer produces: a fully CONTIGUOUS dst (one count==1 run whose pieceSize covers the chunk —
/// e.g. ctx tp1 -> gen tp4, the gen rank's head-slice pool is dense) and a uniformly STRIDED dst
/// (one count==N run — e.g. ctx tp4 -> gen DP, each ctx rank's head slice lands every
/// bytes-per-layer in the gen rank's full-head pool). Either way a whole chunk's scatter plan is a
/// handful of runs instead of one entry per desc, keeping the DATA message (ACK critical path) tiny.
struct BounceScatterRun
{
    std::uint64_t bounceOffset; // first piece's offset within the granted region
    std::uint64_t dstAddr;      // first piece's destination address
    std::uint64_t dstStride;    // dst step between pieces (0 when count==1)
    std::uint32_t bounceStride; // region-offset step between pieces (0 when count==1)
    std::uint32_t pieceSize;    // bytes per piece
    std::uint32_t count;        // number of pieces (>= 1)
};

#pragma pack(pop)

static_assert(sizeof(BounceMsgHeader) == 72, "BounceMsgHeader must be 72 bytes");
static_assert(sizeof(BounceCreditEntry) == 24, "BounceCreditEntry must be 24 bytes");
static_assert(sizeof(BounceScatterRun) == 36, "BounceScatterRun must be 36 bytes");

inline constexpr std::uint32_t kBounceMagic = 0x424E4332U; // 'B''N''C''2'
// The handshake checks the control version before bounce is selected. Version 4: every message has
// the 72-byte header with the receive and request tokens, and the receiver acknowledges a cancel
// with DRAIN_ACK once its destination scatters for the request have finished.
inline constexpr std::uint16_t kBounceVersion = 4U;

// ---- encode (each returns a self-contained blob: header + payload) ----
/// WANT carries the per-chunk byte sizes the sender will write (the receiver allocates a region of
/// each size as it grants) AND the sender's own bounce control endpoint. An EMPTY size list cancels.
/// The endpoint lets the receiver self-bootstrap the reverse control path (addReplyRoute) so
/// GRANT/ACK can flow back when disaggregated serving exchanges metadata only from this sender to
/// the receiver. Payload layout:
///   [count * u32 chunkBytes][u32 endpointLen][endpointLen bytes endpoint]
/// decode via decodeWant.
[[nodiscard]] std::string encodeWant(std::uint64_t requestId, ReceiveToken const& receiveToken,
    RequestToken const& requestToken, std::vector<std::uint32_t> const& chunkBytes, std::string const& endpoint);
/// Cancel/retract a request: a WANT with an EMPTY chunk list (the receiver frees everything it
/// allocated/held for `requestId`). This is the ONLY meaning of an empty WANT — submit() never sends
/// a zero-chunk WANT (a 0-chunk transfer resolves SUCCESS without any WANT) — so an empty chunk list
/// is unambiguously a cancel. Thin named wrapper over encodeWant to make the intent explicit at call
/// sites; the wire form is identical (still a WANT), so it reuses the receiver's onWant/reclaim path.
[[nodiscard]] std::string encodeCancel(std::uint64_t requestId, ReceiveToken const& receiveToken,
    RequestToken const& requestToken, std::string const& endpoint);
[[nodiscard]] std::string encodeGrant(
    std::uint64_t requestId, RequestToken const& requestToken, std::vector<BounceCreditEntry> const& credits);
[[nodiscard]] std::string encodeData(std::uint64_t requestId, ReceiveToken const& receiveToken,
    RequestToken const& requestToken, std::uint32_t chunkIdx, std::uint32_t numChunks, std::uint64_t regionHandle,
    std::vector<BounceScatterRun> const& entries, bool dstIsDram = false);
[[nodiscard]] std::string encodeAck(
    std::uint64_t requestId, RequestToken const& requestToken, std::uint32_t chunkIdx, std::uint64_t regionHandle);
/// NACK: the receiver KNOWS this chunk/request cannot complete (scatter failure, ungrantable chunk
/// size, plan overflow), so the sender fails it now instead of waiting out requestTimeoutMs.
/// Header-only like ACK. The sender fails the WHOLE request on any NACK, so chunkIdx/regionHandle are
/// informational only (0 when the receiver has no chunk context, e.g. a rejected WANT).
[[nodiscard]] std::string encodeNack(
    std::uint64_t requestId, RequestToken const& requestToken, std::uint32_t chunkIdx, std::uint64_t regionHandle);
[[nodiscard]] std::string encodeDrainAck(std::uint64_t requestId, RequestToken const& requestToken);

// ---- decode ----
/// Decode the fixed header. Returns false on short blob, bad magic, or version mismatch.
[[nodiscard]] bool decodeHeader(std::string const& blob, BounceMsgHeader& outHeader);

/// Decode credit entries (GRANT payload). `header.count` entries expected.
[[nodiscard]] bool decodeCredits(
    std::string const& blob, BounceMsgHeader const& header, std::vector<BounceCreditEntry>& out);

/// Decode scatter entries (DATA payload). `header.count` entries expected.
[[nodiscard]] bool decodeScatter(
    std::string const& blob, BounceMsgHeader const& header, std::vector<BounceScatterRun>& out);

/// Decode a WANT: its per-chunk byte sizes (`header.count` entries; empty == cancel) and the
/// sender's bounce control endpoint. Returns false on a malformed/short blob.
[[nodiscard]] bool decodeWant(std::string const& blob, BounceMsgHeader const& header,
    std::vector<std::uint32_t>& outChunkBytes, std::string& outEndpoint);

/// Does a decoded WANT mean "cancel/retract"? (An empty chunk list — see encodeCancel.) Makes the
/// receiver-side intent explicit instead of an inline `chunkBytes.empty()` check.
[[nodiscard]] inline bool isCancelWant(std::vector<std::uint32_t> const& chunkBytes)
{
    return chunkBytes.empty();
}

// ---- handshake (out-of-band, travels in AgentDesc — NOT a control-channel message) ----

/// Which transport carries the bounce control messages. Peers MUST agree — the field stays on the
/// wire so a future alternative transport remains negotiable (an unknown value simply fails the
/// strict handshake equality and falls back to the standard NIXL path).
enum class BounceControlKind : std::uint8_t
{
    kZMQ = 0,
};

/// Bounce capability handshake, advertised in this agent's AgentDesc metadata. A peer that loads
/// the metadata validates compatibility (BounceTransport::registerPeerHandshake) BEFORE ever
/// engaging bounce toward us: incompatible (or absent) handshake -> that peer transparently uses
/// the standard per-desc NIXL path instead of waiting for requestTimeoutMs.
/// Compatibility is strict equality of wireVersion, controlKind, effective maxChunkSizeBytes and
/// requestTimeoutMs. Worker/stream counts, the zero-copy-argument path, allocation granularity and
/// configured arena size are local settings and are not compared. The compared chunk cap is the
/// EFFECTIVE one: min(max_chunk_size, half the usable arena capacity) when the usable arena holds
/// at least two minimum blocks, and min(max_chunk_size, usable arena capacity) for single-block
/// arenas. Arena sizes affect compatibility only when one side clamps below the configured
/// max_chunk_size (for example, unequal 32 MiB and 64 MiB arenas under the default 32 MiB chunk
/// cap); setting the same lower max_chunk_size on both peers restores agreement. The usable
/// arena capacity is carried for diagnostics. The receive token is not compared: it is what a peer
/// must put on every WANT, DATA and cancel it sends to this agent.
struct BounceHandshake
{
    std::uint16_t wireVersion{kBounceVersion};              // control-message codec version; must match exactly
    BounceControlKind controlKind{BounceControlKind::kZMQ}; // must match exactly
    // The largest single allocation this agent's buddy arena can ever grant. Informational only:
    // maxChunkSizeBytes below is already clamped to the effective chunk cap before handshake export.
    std::uint64_t arenaUsableCapacityBytes{0};
    // This agent's effective per-chunk cap after the constructor's half-arena clamp (or full usable
    // capacity on a single-block arena). Peers compare this field exactly, which also keeps their
    // scatter-plan capacities consistent.
    std::uint64_t maxChunkSizeBytes{0};
    // This agent's request_timeout_ms. Peers compare it exactly: the receiver's region lease (2x its
    // value) must exceed the sender's timeout. The quarantine (1x) starts at lease expiry OR at a
    // receiver-side peer teardown (forget()/invalidateRemoteAgent); on the lease path it needs no
    // extra margin of its own.
    std::int32_t requestTimeoutMs{0};
    // This agent's receive token (see BounceMsgHeader::receiveToken). Advertised only here.
    ReceiveToken receiveToken{};
    // Control-channel address: a zmq endpoint (kZMQ).
    std::string endpoint;
};

/// Encode/decode the handshake blob carried in AgentDesc. decode returns false on a short blob,
/// bad magic, or unknown handshake-format version — the caller then treats the peer as
/// non-bounce-capable (fallback), never as an error.
[[nodiscard]] std::string encodeHandshake(BounceHandshake const& handshake);
[[nodiscard]] bool decodeHandshake(std::string const& blob, BounceHandshake& out);

} // namespace tensorrt_llm::executor::kv_cache::bounce
