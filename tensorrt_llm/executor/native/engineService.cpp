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

#include "engineService.h"

#include "engine/v1/common.pb.h"
#include "engine/v1/control.pb.h"
#include "engine/v1/output.pb.h"
#include "engine/v1/session.pb.h"
#include "grpc/health/v1/health.pb.h"

#include <grpc/grpc.h>
#include <grpc/slice.h>
#include <grpc/status.h>
#include <grpcpp/generic/callback_generic_service.h>
#include <grpcpp/security/server_credentials.h>
#include <grpcpp/server.h>
#include <grpcpp/server_builder.h>
#include <grpcpp/support/byte_buffer.h>
#include <grpcpp/support/slice.h>
#include <grpcpp/support/status.h>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#if !defined(_WIN32)
#include <pthread.h>
#include <sched.h>
#endif // !defined(_WIN32)

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

static_assert(std::endian::native == std::endian::little,
    "engineService packs little-endian columns with memcpy and needs a little-endian target");

namespace nb = ::nanobind;

namespace tensorrt_llm::nanobind::engine_service
{
namespace
{

namespace pb = trtllm::engine::v1;
namespace hpb = grpc::health::v1;

using grpc::ByteBuffer;
using grpc::Status;
using grpc::StatusCode;

constexpr std::string_view kSessionStreamMethod = "/trtllm.engine.v1.SessionService/Stream";
constexpr std::string_view kControlPrefix = "/trtllm.engine.v1.ControlService/";
constexpr std::string_view kBlobPrefix = "/trtllm.engine.v1.BlobService/";
constexpr std::string_view kHealthCheckMethod = "/grpc.health.v1.Health/Check";
constexpr std::string_view kHealthWatchMethod = "/grpc.health.v1.Health/Watch";

constexpr int kMaxGrpcMessageBytes = 64 * 1024 * 1024;
// Inbound event queue high-water caps: once reached, streaming reactors pause StartRead()
// (applying HTTP/2 flow-control backpressure) until Python drains below the low-water mark.
constexpr size_t kMaxInboundEvents = 65536;
constexpr size_t kMaxInboundBytes = 256ULL * 1024 * 1024;
constexpr size_t kResumeInboundEvents = kMaxInboundEvents / 2;
constexpr size_t kResumeInboundBytes = kMaxInboundBytes / 2;
// Server-streaming response (e.g. BlobService.FetchBlob) outbound backpressure cap.
constexpr size_t kServerStreamMaxOutboxBytes = 8ULL * 1024 * 1024;
// Maximum grace window to let a healthy in-flight StartWrite finish before issuing TryCancel
// on a non-OK session close, so clients receive the exact UNAVAILABLE / INVALID_ARGUMENT status
// instead of generic CANCELLED whenever the write completes promptly.
constexpr uint64_t kMaxNonOkWriteCancelGraceMs = 500ULL;

using ChannelArgValue = std::variant<int, std::string>;
using ChannelArgEntry = std::pair<std::string, ChannelArgValue>;

constexpr std::array<std::string_view, 11> kControlUnaryRpcs = {{
    "GetInfo",
    "GetLoad",
    "GetKvCapacity",
    "GetIterationStats",
    "GetKvEvents",
    "ReleaseHandoffs",
    "GetTransceiverState",
    "LoraLoad",
    "LoraUnload",
    "LoraList",
    "Admin",
}};

bool isAllowedControlUnaryRpc(std::string_view rpc) noexcept
{
    for (auto const allowed : kControlUnaryRpcs)
    {
        if (rpc == allowed)
        {
            return true;
        }
    }
    return false;
}

// Non-blocking return codes for NativeEngineGrpcServer::sendServerStream().
constexpr int kServerStreamSendClosed = 0;
constexpr int kServerStreamSendQueued = 1;
constexpr int kServerStreamSendFull = 2;

// Event kinds delivered to Python intake threads.
enum class EventKind : int
{
    kSessionOpened = 1,
    kSessionMessage = 2,
    kSessionClientEof = 3,
    kSessionCancelled = 4,
    kUnaryCall = 5,
    kServerStreamOpen = 6,
    kClientStreamMsg = 7,
    kClientStreamEof = 8,
    kCallCancelled = 9,
    kSessionUnsentFrame = 10,
    kServerStreamWritable = 11,
};

struct EventKindExport
{
    char const* pyAttr;
    EventKind kind;
};

constexpr std::array<EventKindExport, 11> kEventKindExports = {{
    {"EVT_SESSION_OPENED", EventKind::kSessionOpened},
    {"EVT_SESSION_MESSAGE", EventKind::kSessionMessage},
    {"EVT_SESSION_CLIENT_EOF", EventKind::kSessionClientEof},
    {"EVT_SESSION_CANCELLED", EventKind::kSessionCancelled},
    {"EVT_UNARY_CALL", EventKind::kUnaryCall},
    {"EVT_SERVER_STREAM_OPEN", EventKind::kServerStreamOpen},
    {"EVT_CLIENT_STREAM_MSG", EventKind::kClientStreamMsg},
    {"EVT_CLIENT_STREAM_EOF", EventKind::kClientStreamEof},
    {"EVT_CALL_CANCELLED", EventKind::kCallCancelled},
    {"EVT_SESSION_UNSENT_FRAME", EventKind::kSessionUnsentFrame},
    {"EVT_SERVER_STREAM_WRITABLE", EventKind::kServerStreamWritable},
}};

// ---------------------------------------------------------------------------
// Utility helpers (no GIL, pure C++)
// ---------------------------------------------------------------------------

constexpr size_t kMaxCancelStatusDescBytes = 1024;

// Sanitize a gRPC status description before passing to grpc_call_cancel_with_status().
// chttp2 close_from_api() writes the cancel message raw into a single HTTP/2 HEADERS frame,
// so bound the output to <= kMaxCancelStatusDescBytes, avoid splitting multi-byte UTF-8 code
// points at the truncation boundary, and percent-encode '%' and bytes outside 0x20..0x7E.
std::string sanitizeCancelStatusDescription(std::string_view raw)
{
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(std::min(raw.size(), kMaxCancelStatusDescBytes));

    size_t i = 0;
    while (i < raw.size())
    {
        unsigned char const lead = static_cast<unsigned char>(raw[i]);
        size_t seqLen = 1;
        if (lead < 0x80)
        {
            seqLen = 1;
        }
        else if ((lead & 0xE0) == 0xC0 && i + 1 < raw.size() && (static_cast<unsigned char>(raw[i + 1]) & 0xC0) == 0x80)
        {
            seqLen = 2;
        }
        else if ((lead & 0xF0) == 0xE0 && i + 2 < raw.size() && (static_cast<unsigned char>(raw[i + 1]) & 0xC0) == 0x80
            && (static_cast<unsigned char>(raw[i + 2]) & 0xC0) == 0x80)
        {
            seqLen = 3;
        }
        else if ((lead & 0xF8) == 0xF0 && i + 3 < raw.size() && (static_cast<unsigned char>(raw[i + 1]) & 0xC0) == 0x80
            && (static_cast<unsigned char>(raw[i + 2]) & 0xC0) == 0x80
            && (static_cast<unsigned char>(raw[i + 3]) & 0xC0) == 0x80)
        {
            seqLen = 4;
        }

        size_t encodedLen = 0;
        for (size_t k = 0; k < seqLen; ++k)
        {
            unsigned char const b = static_cast<unsigned char>(raw[i + k]);
            bool const needsEncode = (b < 0x20 || b > 0x7E || b == '%');
            encodedLen += needsEncode ? 3 : 1;
        }
        if (out.size() + encodedLen > kMaxCancelStatusDescBytes)
        {
            break;
        }

        for (size_t k = 0; k < seqLen; ++k)
        {
            unsigned char const b = static_cast<unsigned char>(raw[i + k]);
            if (b < 0x20 || b > 0x7E || b == '%')
            {
                out.push_back('%');
                out.push_back(kHex[(b >> 4) & 0x0F]);
                out.push_back(kHex[b & 0x0F]);
            }
            else
            {
                out.push_back(static_cast<char>(b));
            }
        }
        i += seqLen;
    }
    return out;
}

// Cancel a server-side call while preserving its non-OK status code and sanitized description.
// Falls back to ctx->TryCancel() for OK statuses or when c_call() is null.
void cancelServerContextWithStatus(grpc::CallbackServerContext* ctx, Status const& status)
{
    if (ctx == nullptr)
    {
        return;
    }
    if (!status.ok())
    {
        grpc_call* rawCall = ctx->c_call();
        if (rawCall != nullptr)
        {
            int const rawCode = static_cast<int>(status.error_code());
            // Strictly clamp into gRPC non-OK status range [1, 16]; chttp2 aborts on codes >= 100.
            grpc_status_code const code
                = (rawCode >= 1 && rawCode <= 16) ? static_cast<grpc_status_code>(rawCode) : GRPC_STATUS_UNKNOWN;
            std::string const desc = sanitizeCancelStatusDescription(status.error_message());
            grpc_call_cancel_with_status(rawCall, code, desc.c_str(), nullptr);
            return;
        }
    }
    ctx->TryCancel();
}

std::string toString(ByteBuffer const& buffer)
{
    std::string out;
    grpc::Slice single;
    if (buffer.TrySingleSlice(&single).ok())
    {
        out.assign(reinterpret_cast<char const*>(single.begin()), single.size());
        return out;
    }
    std::vector<grpc::Slice> slices;
    if (!buffer.Dump(&slices).ok())
    {
        return out;
    }
    out.reserve(buffer.Length());
    for (auto const& slice : slices)
    {
        out.append(reinterpret_cast<char const*>(slice.begin()), slice.size());
    }
    return out;
}

ByteBuffer toBuffer(std::string_view data)
{
    grpc::Slice slice = data.empty() ? grpc::Slice() : grpc::Slice(data.data(), data.size());
    return ByteBuffer(&slice, 1);
}

template <typename MsgT>
bool parseFromBuffer(ByteBuffer const& buffer, MsgT* msg)
{
    grpc::Slice single;
    if (buffer.TrySingleSlice(&single).ok())
    {
        if (single.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            return false;
        }
        return msg->ParseFromArray(single.begin(), static_cast<int>(single.size()));
    }
    std::string const raw = toString(buffer);
    return msg->ParseFromString(raw);
}

template <typename MsgT>
ByteBuffer serializeToBuffer(MsgT const& msg)
{
    size_t const sz = msg.ByteSizeLong();
    if (sz == 0)
    {
        grpc::Slice emptySlice;
        return ByteBuffer(&emptySlice, 1);
    }
    grpc_slice raw = grpc_slice_malloc(sz);
    msg.SerializeWithCachedSizesToArray(GRPC_SLICE_START_PTR(raw));
    grpc::Slice slice(raw, grpc::Slice::STEAL_REF);
    return ByteBuffer(&slice, 1);
}

uint64_t steadyNowNs()
{
    auto const now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

// Safely clamp a Python double timeout (seconds) into finite nanoseconds without signed int64 UB.
std::chrono::nanoseconds clampTimeoutNs(double sec, double minSec, double maxSec)
{
    double clamped = minSec;
    if (std::isnan(sec))
    {
        clamped = minSec;
    }
    else if (sec <= minSec)
    {
        clamped = minSec;
    }
    else if (sec >= maxSec || std::isinf(sec))
    {
        clamped = maxSec;
    }
    else
    {
        clamped = sec;
    }
    return std::chrono::nanoseconds(static_cast<int64_t>(clamped * 1e9));
}

#if !defined(_WIN32)
// Parse a non-negative integer CPU ID strictly within [0, CPU_SETSIZE - 1], rejecting garbage
// or overflow. Returns std::nullopt if the token is empty or malformed.
std::optional<int> parseCpuIdToken(std::string_view token)
{
    size_t start = 0;
    while (start < token.size() && std::isspace(static_cast<unsigned char>(token[start])))
    {
        ++start;
    }
    size_t end = token.size();
    while (end > start && std::isspace(static_cast<unsigned char>(token[end - 1])))
    {
        --end;
    }
    if (start == end)
    {
        return std::nullopt;
    }
    std::string trimmed(token.substr(start, end - start));
    if (!std::isdigit(static_cast<unsigned char>(trimmed[0])))
    {
        return std::nullopt;
    }
    errno = 0;
    char* endPtr = nullptr;
    unsigned long val = std::strtoul(trimmed.c_str(), &endPtr, 10);
    if (endPtr != trimmed.c_str() + trimmed.size() || errno == ERANGE)
    {
        return std::nullopt;
    }
    if (val >= static_cast<unsigned long>(CPU_SETSIZE))
    {
        return std::nullopt;
    }
    return static_cast<int>(val);
}

// Parse comma/range CPU list such as "0-3, 8, 10-11".
// Trims whitespace around tokens and range bounds, validates every ID strictly < CPU_SETSIZE,
// and guards against integer overflow or unbounded loops on malformed/large ranges.
std::vector<int> parseCpuList(std::string const& spec)
{
    std::vector<int> cpus;
    constexpr int kMaxCpuId = CPU_SETSIZE - 1;
    size_t i = 0;
    while (i < spec.size())
    {
        size_t j = spec.find(',', i);
        if (j == std::string::npos)
        {
            j = spec.size();
        }
        std::string_view part(spec.data() + i, j - i);
        size_t dash = part.find('-');
        if (dash == std::string_view::npos)
        {
            if (auto cpu = parseCpuIdToken(part); cpu.has_value())
            {
                cpus.push_back(*cpu);
            }
        }
        else
        {
            auto loOpt = parseCpuIdToken(part.substr(0, dash));
            auto hiOpt = parseCpuIdToken(part.substr(dash + 1));
            if (loOpt.has_value() && hiOpt.has_value())
            {
                int const lo = std::max(0, *loOpt);
                int const hi = std::min(kMaxCpuId, *hiOpt);
                if (lo <= hi)
                {
                    for (int c = lo; c <= hi; ++c)
                    {
                        cpus.push_back(c);
                    }
                }
            }
        }
        i = j + 1;
    }
    return cpus;
}
#endif // !defined(_WIN32)

void maybeApplyGrpcCoreAffinity(std::string const& coreList)
{
#if defined(_WIN32)
    (void) coreList;
    return;
#else
    if (coreList.empty())
    {
        return;
    }
    thread_local std::string appliedSpec;
    if (appliedSpec == coreList)
    {
        return;
    }
    auto cpus = parseCpuList(coreList);
    if (cpus.empty())
    {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus)
    {
        if (c >= 0 && c < CPU_SETSIZE)
        {
            CPU_SET(c, &set);
        }
    }
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    appliedSpec = coreList;
#endif // defined(_WIN32)
}

// Map ControlService HealthState enum to grpc.health.v1.HealthCheckResponse::ServingStatus.
bool mapHealthStatus(std::string const& service, int healthState, hpb::HealthCheckResponse::ServingStatus* out)
{
    if (service == "liveness")
    {
        *out = (healthState != static_cast<int>(pb::HEALTH_STATE_DEAD)) ? hpb::HealthCheckResponse::SERVING
                                                                        : hpb::HealthCheckResponse::NOT_SERVING;
        return true;
    }
    if (service.empty() || service == "readiness" || service == "inference")
    {
        bool ok = (healthState == static_cast<int>(pb::HEALTH_STATE_SERVING)
            || healthState == static_cast<int>(pb::HEALTH_STATE_DEGRADED));
        *out = ok ? hpb::HealthCheckResponse::SERVING : hpb::HealthCheckResponse::NOT_SERVING;
        return true;
    }
    return false;
}

// Extract lowercase invocation metadata pairs from ServerContext.
std::vector<std::pair<std::string, std::string>> extractMetadata(grpc::CallbackServerContext const* ctx)
{
    std::vector<std::pair<std::string, std::string>> out;
    if (ctx == nullptr)
    {
        return out;
    }
    for (auto const& [k, v] : ctx->client_metadata())
    {
        std::string key(k.data(), k.size());
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return std::tolower(c); });
        out.emplace_back(std::move(key), std::string(v.data(), v.size()));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Native Frame coalescing (merges consecutive Frame messages when backlogged)
// ---------------------------------------------------------------------------

// Fast zero-allocation protobuf wire peek for ServerMessage.frame.frame_seq without
// deserializing the full Frame payload (which may contain multi-MB inline tensors/logprobs).
// Wire layout from session.proto / output.proto:
//   ServerMessage.frame = field 2 (wire type 2 = length-delimited, tag byte 0x12)
//   Frame.frame_seq     = field 1 (wire type 0 = varint, tag byte 0x08)
bool readVarint(uint8_t const* data, size_t size, size_t* pos, uint64_t* out)
{
    uint64_t result = 0;
    unsigned shift = 0;
    while (*pos < size)
    {
        uint8_t const b = data[(*pos)++];
        if (shift == 63 && (b & 0xFEU) != 0)
        {
            return false;
        }
        result |= static_cast<uint64_t>(b & 0x7FU) << shift;
        if ((b & 0x80U) == 0)
        {
            *out = result;
            return true;
        }
        shift += 7;
        if (shift >= 64)
        {
            return false;
        }
    }
    return false;
}

bool skipProtoField(uint8_t const* data, size_t size, size_t* pos, uint32_t wireType)
{
    switch (wireType)
    {
    case 0: // varint
    {
        uint64_t ignored = 0;
        return readVarint(data, size, pos, &ignored);
    }
    case 1: // 64-bit
        if (size - *pos < 8)
        {
            return false;
        }
        *pos += 8;
        return true;
    case 2: // length-delimited
    {
        uint64_t len = 0;
        if (!readVarint(data, size, pos, &len) || len > static_cast<uint64_t>(size - *pos))
        {
            return false;
        }
        *pos += static_cast<size_t>(len);
        return true;
    }
    case 5: // 32-bit
        if (size - *pos < 4)
        {
            return false;
        }
        *pos += 4;
        return true;
    default: return false;
    }
}

bool readTag(uint8_t const* data, size_t size, size_t* pos, uint32_t* fieldNum, uint32_t* wireType)
{
    uint64_t tag = 0;
    if (!readVarint(data, size, pos, &tag))
    {
        return false;
    }
    uint64_t const field = tag >> 3;
    if (field == 0 || field > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
    {
        return false;
    }
    *fieldNum = static_cast<uint32_t>(field);
    *wireType = static_cast<uint32_t>(tag & 0x7U);
    return true;
}

bool readLengthDelimitedSlice(uint8_t const* data, size_t size, size_t* pos, size_t* subBegin, size_t* subEnd)
{
    uint64_t len = 0;
    if (!readVarint(data, size, pos, &len) || len > static_cast<uint64_t>(size - *pos))
    {
        return false;
    }
    *subBegin = *pos;
    *subEnd = *pos + static_cast<size_t>(len);
    *pos = *subEnd;
    return true;
}

bool scanSubmessageVarint(uint8_t const* data, size_t begin, size_t end, uint32_t targetField, uint64_t* outVal,
    bool* found, bool stopOnFirst)
{
    size_t spos = begin;
    uint64_t val = 0;
    bool seen = false;
    while (spos < end)
    {
        uint32_t fieldNum = 0;
        uint32_t wireType = 0;
        if (!readTag(data, end, &spos, &fieldNum, &wireType))
        {
            return false;
        }
        if (fieldNum == targetField && wireType == 0)
        {
            if (!readVarint(data, end, &spos, &val))
            {
                return false;
            }
            seen = true;
            if (stopOnFirst)
            {
                break;
            }
        }
        else if (!skipProtoField(data, end, &spos, wireType))
        {
            return false;
        }
    }
    *outVal = seen ? val : 0;
    if (found != nullptr)
    {
        *found = seen;
    }
    return true;
}

bool peekFrameSeqWire(std::string_view serialized, uint64_t* outSeq)
{
    auto const* data = reinterpret_cast<uint8_t const*>(serialized.data());
    size_t const size = serialized.size();
    size_t pos = 0;
    bool hasFrame = false;
    uint64_t seq = 0;
    while (pos < size)
    {
        uint32_t fieldNum = 0;
        uint32_t wireType = 0;
        if (!readTag(data, size, &pos, &fieldNum, &wireType))
        {
            return false;
        }
        if (fieldNum == 2 && wireType == 2)
        {
            size_t subBegin = 0;
            size_t subEnd = 0;
            if (!readLengthDelimitedSlice(data, size, &pos, &subBegin, &subEnd))
            {
                return false;
            }
            uint64_t subSeq = 0;
            bool subFound = false;
            if (!scanSubmessageVarint(
                    data, subBegin, subEnd, /*targetField=*/1U, &subSeq, &subFound, /*stopOnFirst=*/false))
            {
                return false;
            }
            if (!hasFrame)
            {
                hasFrame = true;
                seq = subSeq;
            }
            else if (subFound)
            {
                seq = subSeq;
            }
            continue;
        }
        if ((fieldNum == 1 || fieldNum == 3 || fieldNum == 4 || fieldNum == 5 || fieldNum == 6) && wireType == 2)
        {
            hasFrame = false;
            seq = 0;
        }
        if (!skipProtoField(data, size, &pos, wireType))
        {
            return false;
        }
    }
    if (!hasFrame)
    {
        return false;
    }
    *outSeq = seq;
    return true;
}

// Fast zero-allocation protobuf wire peek for ServerMessage.notice.kind == SESSION_NOTICE_KIND_ENGINE_DEAD.
// Wire layout from session.proto:
//   ServerMessage.notice = field 4 (wire type 2 = length-delimited)
//   SessionNotice.kind   = field 1 (wire type 0 = varint, value 2 = ENGINE_DEAD)
bool peekEngineDeadNoticeWire(std::string_view serialized)
{
    auto const* data = reinterpret_cast<uint8_t const*>(serialized.data());
    size_t const size = serialized.size();
    size_t pos = 0;
    bool hasNotice = false;
    bool isEngineDead = false;
    while (pos < size)
    {
        uint32_t fieldNum = 0;
        uint32_t wireType = 0;
        if (!readTag(data, size, &pos, &fieldNum, &wireType))
        {
            return false;
        }
        if (fieldNum == 4 && wireType == 2)
        {
            size_t subBegin = 0;
            size_t subEnd = 0;
            if (!readLengthDelimitedSlice(data, size, &pos, &subBegin, &subEnd))
            {
                return false;
            }
            uint64_t kind = 0;
            bool subFound = false;
            if (!scanSubmessageVarint(
                    data, subBegin, subEnd, /*targetField=*/1U, &kind, &subFound, /*stopOnFirst=*/false))
            {
                return false;
            }
            if (!hasNotice)
            {
                hasNotice = true;
                isEngineDead = subFound && (kind == static_cast<uint64_t>(pb::SESSION_NOTICE_KIND_ENGINE_DEAD));
            }
            else if (subFound)
            {
                isEngineDead = (kind == static_cast<uint64_t>(pb::SESSION_NOTICE_KIND_ENGINE_DEAD));
            }
            continue;
        }
        if ((fieldNum == 1 || fieldNum == 2 || fieldNum == 3 || fieldNum == 5 || fieldNum == 6) && wireType == 2)
        {
            hasNotice = false;
            isEngineDead = false;
        }
        if (!skipProtoField(data, size, &pos, wireType))
        {
            return false;
        }
    }
    return isEngineDead;
}

// Fast zero-allocation protobuf wire peek for ClientMessage's consumed_frame_seq without
// deserializing full SubmitBatch/CancelBatch/Progress payloads (which may contain large prompts).
// Wire layout from session.proto:
//   ClientMessage.open         = field 1 (SessionOpen; no consumed_frame_seq)
//   ClientMessage.submit_batch = field 2 -> SubmitBatch.consumed_frame_seq = field 2 (varint)
//   ClientMessage.cancel_batch = field 3 -> CancelBatch.consumed_frame_seq = field 4 (varint)
//   ClientMessage.progress     = field 4 -> Progress.consumed_frame_seq    = field 1 (varint)
// Follows protobuf oneof / scalar last-value-wins semantics and returns 0 on absent or malformed
// wire data without out-of-bounds reads.
uint64_t peekClientConsumedFrameSeqWire(std::string_view raw)
{
    auto const* data = reinterpret_cast<uint8_t const*>(raw.data());
    size_t const size = raw.size();
    size_t pos = 0;
    uint64_t consumedSeq = 0;
    uint32_t activePayloadField = 0;

    while (pos < size)
    {
        uint32_t fieldNum = 0;
        uint32_t wireType = 0;
        if (!readTag(data, size, &pos, &fieldNum, &wireType))
        {
            return 0;
        }
        if ((fieldNum == 1 || fieldNum == 2 || fieldNum == 3 || fieldNum == 4) && wireType == 2)
        {
            size_t subBegin = 0;
            size_t subEnd = 0;
            if (!readLengthDelimitedSlice(data, size, &pos, &subBegin, &subEnd))
            {
                return 0;
            }
            if (fieldNum == 1)
            {
                activePayloadField = 1;
                consumedSeq = 0;
            }
            else
            {
                uint32_t const targetField = (fieldNum == 2) ? 2U : ((fieldNum == 3) ? 4U : 1U);
                uint64_t subSeq = 0;
                bool subFound = false;
                if (!scanSubmessageVarint(
                        data, subBegin, subEnd, targetField, &subSeq, &subFound, /*stopOnFirst=*/false))
                {
                    return 0;
                }
                if (activePayloadField != fieldNum)
                {
                    activePayloadField = fieldNum;
                    consumedSeq = subFound ? subSeq : 0;
                }
                else if (subFound)
                {
                    consumedSeq = subSeq;
                }
            }
            continue;
        }
        if (!skipProtoField(data, size, &pos, wireType))
        {
            return 0;
        }
    }
    return consumedSeq;
}

template <typename T>
T readLE(char const* p)
{
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template <typename T>
void appendLE(std::string& dst, T v)
{
    char buf[sizeof(T)];
    std::memcpy(buf, &v, sizeof(T));
    dst.append(buf, sizeof(T));
}

// Append a Frame's CSR offset column (u32[N+1]) onto dst (u32[M+1]).
void appendCsrOffsets(std::string& dst, std::string const& src)
{
    if (src.size() < 4)
    {
        return;
    }
    if (dst.size() < 4)
    {
        dst = src;
        return;
    }
    uint32_t const base = readLE<uint32_t>(dst.data() + dst.size() - 4);
    uint32_t const src0 = readLE<uint32_t>(src.data());
    size_t const count = src.size() / 4;
    dst.reserve(dst.size() + (count - 1) * 4);
    for (size_t i = 1; i < count; ++i)
    {
        uint32_t const v = readLE<uint32_t>(src.data() + i * 4);
        appendLE<uint32_t>(dst, base + (v - src0));
    }
}

void padZeroBytes(std::string& dst, size_t nBytes)
{
    if (nBytes > 0)
    {
        dst.append(nBytes, '\0');
    }
}

template <typename T>
void padRepeatLE(std::string& dst, size_t count, T val)
{
    dst.reserve(dst.size() + count * sizeof(T));
    char buf[sizeof(T)];
    std::memcpy(buf, &val, sizeof(T));
    for (size_t i = 0; i < count; ++i)
    {
        dst.append(buf, sizeof(T));
    }
}

constexpr uint32_t kNoReplaceFrom = 0xFFFFFFFFU;
constexpr uint32_t kNoExtraIndex = 0xFFFFFFFFU;
constexpr uint32_t kNoStopIndexU32 = 0xFFFFFFFFU;

constexpr uint16_t kRowFlagFirstRow = static_cast<uint16_t>(pb::ROW_FLAG_FIRST_ROW);
constexpr uint16_t kRowFlagSeqFinal = static_cast<uint16_t>(pb::ROW_FLAG_SEQ_FINAL);
constexpr uint16_t kRowFlagRequestDone = static_cast<uint16_t>(pb::ROW_FLAG_REQUEST_DONE);
constexpr uint16_t kRowFlagHasExtra = static_cast<uint16_t>(pb::ROW_FLAG_HAS_EXTRA);
constexpr uint16_t kRowFlagHasLogprobs = static_cast<uint16_t>(pb::ROW_FLAG_HAS_LOGPROBS);
constexpr uint16_t kRowFlagOmitFirstLogprob = static_cast<uint16_t>(pb::ROW_FLAG_OMIT_FIRST_LOGPROB);
constexpr uint16_t kRowFlagHasCumLogprob = static_cast<uint16_t>(pb::ROW_FLAG_HAS_CUM_LOGPROB);

constexpr uint16_t kKnownRowFlagsMask = kRowFlagFirstRow | kRowFlagSeqFinal | kRowFlagRequestDone | kRowFlagHasExtra
    | kRowFlagHasLogprobs | kRowFlagOmitFirstLogprob | kRowFlagHasCumLogprob;

// Disallow folding rows carrying extra/logprobs/cum_logprob or any unknown/reserved high bits
// (bits 7..15, common.proto:76-77) so unknown future flags are never stripped during folding.
constexpr uint16_t kRowFoldDisallowedFlags = kRowFlagHasExtra | kRowFlagHasLogprobs | kRowFlagOmitFirstLogprob
    | kRowFlagHasCumLogprob | static_cast<uint16_t>(~kKnownRowFlagsMask);

struct RowKey
{
    uint64_t handle = 0;
    uint32_t seq = 0;

    bool operator==(RowKey const& other) const noexcept
    {
        return handle == other.handle && seq == other.seq;
    }
};

struct RowKeyHash
{
    size_t operator()(RowKey const& k) const noexcept
    {
        uint64_t h = k.handle ^ (static_cast<uint64_t>(k.seq) * 0x9E3779B97F4A7C15ULL);
        h ^= (h >> 33);
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= (h >> 33);
        return static_cast<size_t>(h);
    }
};

// Lightweight view over a Frame's validated columnar buffers for in-row pure-decode folding.
struct FrameColumnsView
{
    pb::Frame const* frame = nullptr;
    uint32_t nRows = 0;
    uint32_t nTokens = 0;
    bool hasSeq = false;
    bool hasStopIndex = false;
    bool hasReplaceFrom = false;
    bool hasCumLogprob = false;
    bool hasDecodingIter = false;
    bool hasCachedTokens = false;
    bool hasExtraIndex = false;
    bool hasAvgDecoded = false;
    bool hasLpSampled = false;
    bool hasLpRank = false;
    bool hasLpTopk = false;

    uint64_t handle(uint32_t i) const
    {
        return readLE<uint64_t>(frame->handle().data() + static_cast<size_t>(i) * 8);
    }

    uint32_t seq(uint32_t i) const
    {
        return hasSeq ? readLE<uint32_t>(frame->seq().data() + static_cast<size_t>(i) * 4) : 0U;
    }

    uint8_t finish(uint32_t i) const
    {
        return static_cast<uint8_t>(frame->finish()[i]);
    }

    uint16_t rowFlags(uint32_t i) const
    {
        return readLE<uint16_t>(frame->row_flags().data() + static_cast<size_t>(i) * 2);
    }

    uint32_t tokenStart(uint32_t i) const
    {
        return readLE<uint32_t>(frame->token_offsets().data() + static_cast<size_t>(i) * 4);
    }

    uint32_t tokenEnd(uint32_t i) const
    {
        return readLE<uint32_t>(frame->token_offsets().data() + static_cast<size_t>(i + 1) * 4);
    }

    uint32_t stopIndexU32(uint32_t i) const
    {
        return hasStopIndex ? readLE<uint32_t>(frame->stop_index().data() + static_cast<size_t>(i) * 4)
                            : kNoStopIndexU32;
    }

    uint32_t replaceFrom(uint32_t i) const
    {
        return hasReplaceFrom ? readLE<uint32_t>(frame->replace_from().data() + static_cast<size_t>(i) * 4)
                              : kNoReplaceFrom;
    }

    uint64_t cumLogprobBits(uint32_t i, uint64_t nanDBits) const
    {
        return hasCumLogprob ? readLE<uint64_t>(frame->cum_logprob().data() + static_cast<size_t>(i) * 8) : nanDBits;
    }

    uint32_t decodingIter(uint32_t i) const
    {
        return hasDecodingIter ? readLE<uint32_t>(frame->decoding_iter().data() + static_cast<size_t>(i) * 4) : 0U;
    }

    uint32_t cachedTokens(uint32_t i) const
    {
        return hasCachedTokens ? readLE<uint32_t>(frame->cached_tokens().data() + static_cast<size_t>(i) * 4) : 0U;
    }

    uint32_t extraIndex(uint32_t i) const
    {
        return hasExtraIndex ? readLE<uint32_t>(frame->extra_index().data() + static_cast<size_t>(i) * 4)
                             : kNoExtraIndex;
    }

    uint32_t avgDecodedBits(uint32_t i, uint32_t nanFBits) const
    {
        return hasAvgDecoded
            ? readLE<uint32_t>(frame->avg_decoded_tokens_per_iter().data() + static_cast<size_t>(i) * 4)
            : nanFBits;
    }

    bool isRowReplaceFromAbsent(uint32_t i) const
    {
        return replaceFrom(i) == kNoReplaceFrom;
    }

    bool isRowExtraAbsent(uint32_t i) const
    {
        return (rowFlags(i) & kRowFlagHasExtra) == 0 && extraIndex(i) == kNoExtraIndex;
    }
};

bool initFrameColumnsView(pb::Frame const& frame, FrameColumnsView* out)
{
    uint32_t const n = frame.n_rows();
    out->frame = &frame;
    out->nRows = n;
    if (n == 0)
    {
        out->nTokens = 0;
        return frame.tokens().empty();
    }
    if (frame.handle().size() != static_cast<size_t>(n) * 8 || frame.finish().size() != static_cast<size_t>(n)
        || frame.row_flags().size() != static_cast<size_t>(n) * 2
        || frame.token_offsets().size() != (static_cast<size_t>(n) + 1) * 4)
    {
        return false;
    }
    uint32_t prevOff = readLE<uint32_t>(frame.token_offsets().data());
    if (prevOff != 0)
    {
        return false;
    }
    for (uint32_t i = 1; i <= n; ++i)
    {
        uint32_t const cur = readLE<uint32_t>(frame.token_offsets().data() + static_cast<size_t>(i) * 4);
        if (cur < prevOff)
        {
            return false;
        }
        prevOff = cur;
    }
    if (frame.tokens().size() != static_cast<size_t>(prevOff) * 4)
    {
        return false;
    }
    out->nTokens = prevOff;

    auto checkOptionalCol = [n](std::string const& col, size_t elemBytes, bool* present) -> bool
    {
        if (col.empty())
        {
            *present = false;
            return true;
        }
        if (col.size() != static_cast<size_t>(n) * elemBytes)
        {
            return false;
        }
        *present = true;
        return true;
    };
    if (!checkOptionalCol(frame.seq(), 4, &out->hasSeq) || !checkOptionalCol(frame.stop_index(), 4, &out->hasStopIndex)
        || !checkOptionalCol(frame.replace_from(), 4, &out->hasReplaceFrom)
        || !checkOptionalCol(frame.cum_logprob(), 8, &out->hasCumLogprob)
        || !checkOptionalCol(frame.decoding_iter(), 4, &out->hasDecodingIter)
        || !checkOptionalCol(frame.cached_tokens(), 4, &out->hasCachedTokens)
        || !checkOptionalCol(frame.extra_index(), 4, &out->hasExtraIndex)
        || !checkOptionalCol(frame.avg_decoded_tokens_per_iter(), 4, &out->hasAvgDecoded))
    {
        return false;
    }

    size_t const nTok = static_cast<size_t>(out->nTokens);
    if (!frame.lp_sampled().empty())
    {
        if (frame.lp_sampled().size() != nTok * 4)
        {
            return false;
        }
        out->hasLpSampled = true;
    }
    if (!frame.lp_rank().empty())
    {
        if (frame.lp_rank().size() != nTok * 4)
        {
            return false;
        }
        out->hasLpRank = true;
    }
    if (!frame.lp_topk_offsets().empty())
    {
        if (frame.lp_topk_offsets().size() != (nTok + 1) * 4)
        {
            return false;
        }
        uint32_t prevCand = readLE<uint32_t>(frame.lp_topk_offsets().data());
        if (prevCand != 0)
        {
            return false;
        }
        for (size_t i = 1; i <= nTok; ++i)
        {
            uint32_t const cur = readLE<uint32_t>(frame.lp_topk_offsets().data() + i * 4);
            if (cur < prevCand)
            {
                return false;
            }
            prevCand = cur;
        }
        if (frame.lp_topk_ids().size() != static_cast<size_t>(prevCand) * 4
            || frame.lp_topk_logprobs().size() != static_cast<size_t>(prevCand) * 4)
        {
            return false;
        }
        out->hasLpTopk = true;
    }
    return true;
}

bool isValidAvgDecodedBits(uint32_t bits)
{
    float v = 0.0F;
    std::memcpy(&v, &bits, sizeof(v));
    return !std::isnan(v) && v != 0.0F;
}

// Coalesce `src` Frame into `dst` Frame (strictly preserving CSR offsets, optional columns,
// extra_index remapping, logprobs presence alignment, and piggybacked acks/stats/lora).
// When eligible, folds consecutive/matching (handle, seq) pure-decode rows in-place so their
// token slices concatenate into one row while preserving exact column alignment and sparse
// extra_index / logprobs / replace_from semantics for all non-folded rows.
// Returns false if merging would exceed row or byte limits.
bool coalesceFrameInto(pb::Frame& dst, pb::Frame const& src, uint32_t maxRows, uint32_t maxBytes)
{
    uint32_t const n1 = dst.n_rows();
    uint32_t const n2 = src.n_rows();
    uint64_t const rawTotalRows = static_cast<uint64_t>(n1) + static_cast<uint64_t>(n2);
    if (rawTotalRows > std::numeric_limits<uint32_t>::max())
    {
        return false;
    }

    uint32_t const t1 = static_cast<uint32_t>(dst.tokens().size() / 4);
    uint32_t const t2 = static_cast<uint32_t>(src.tokens().size() / 4);
    if (static_cast<uint64_t>(t1) + static_cast<uint64_t>(t2) > std::numeric_limits<uint32_t>::max())
    {
        return false;
    }

    // Validate both frames' columnar layouts before coalescing so malformed columns never reach
    // the append-only or folded merge paths.
    FrameColumnsView dstView;
    FrameColumnsView srcView;
    if (!initFrameColumnsView(dst, &dstView) || !initFrameColumnsView(src, &srcView))
    {
        return false;
    }
    bool const viewsValid = (n1 > 0 && n2 > 0);

    // Build fold plan across both dst->src and within-src consecutive pure-decode rows.
    // For each row j in src:
    //   - foldTarget[j] < n1          => fold into dst row foldTarget[j]
    //   - foldTarget[j] in [n1,n1+n2) => fold into earlier non-folded src row (foldTarget[j] - n1)
    //   - foldTarget[j] == kNoFold    => keep as its own output row
    constexpr uint32_t kNoFold = 0xFFFFFFFFU;
    std::vector<uint32_t> foldTarget;
    uint32_t foldedCount = 0;

    if (viewsValid)
    {
        // Track the latest (tail) output row for each (handle, seq) and whether it is foldable,
        // along with the highest emitted output-row index per handle so folding a
        // ROW_FLAG_REQUEST_DONE row never moves REQUEST_DONE ahead of another sequence's row for
        // the same handle (common.proto:86-88: "last row of the request").
        // A tail row is foldable iff it is non-terminal (FINISH_REASON_NOT_FINISHED, no SEQ_FINAL /
        // REQUEST_DONE), has no extra, no replace_from, no logprobs/cum_logprob, and no unknown
        // reserved row_flags bits.
        // Any later row for the same (handle, seq) supersedes the previous tail.
        std::unordered_map<RowKey, uint32_t, RowKeyHash> tailRowByKey;
        tailRowByKey.reserve(static_cast<size_t>(n1));
        std::unordered_map<uint64_t, uint32_t> lastOutputRowByHandle;
        lastOutputRowByHandle.reserve(static_cast<size_t>(n1));
        for (uint32_t i = 0; i < n1; ++i)
        {
            uint64_t const h = dstView.handle(i);
            lastOutputRowByHandle[h] = i;
            RowKey const key{h, dstView.seq(i)};
            uint16_t const flags = dstView.rowFlags(i);
            uint8_t const fin = dstView.finish(i);
            bool const eligibleTail = (fin == static_cast<uint8_t>(pb::FINISH_REASON_NOT_FINISHED))
                && ((flags & (kRowFlagSeqFinal | kRowFlagRequestDone | kRowFoldDisallowedFlags)) == 0)
                && dstView.isRowExtraAbsent(i) && dstView.isRowReplaceFromAbsent(i);
            if (eligibleTail)
            {
                tailRowByKey[key] = i;
            }
            else
            {
                tailRowByKey.erase(key);
            }
        }

        foldTarget.assign(n2, kNoFold);
        // Track whether each src row was folded carrying ROW_FLAG_REQUEST_DONE into a target row
        // so that if any subsequent non-folded row for the same handle is emitted later in src,
        // we can reject folding that REQUEST_DONE row retroactively before building output.
        std::unordered_map<uint64_t, uint32_t> foldedReqDoneSrcIdxByHandle;
        for (uint32_t j = 0; j < n2; ++j)
        {
            uint64_t const h = srcView.handle(j);
            RowKey const key{h, srcView.seq(j)};
            uint16_t const sFlags = srcView.rowFlags(j);
            uint8_t const sFin = srcView.finish(j);
            bool const sHasRequestDone = (sFlags & kRowFlagRequestDone) != 0;
            bool const sTerminal = (sFin != static_cast<uint8_t>(pb::FINISH_REASON_NOT_FINISHED))
                || ((sFlags & (kRowFlagSeqFinal | kRowFlagRequestDone)) != 0);
            bool const sHasDisallowed = ((sFlags & kRowFoldDisallowedFlags) != 0) || !srcView.isRowExtraAbsent(j)
                || !srcView.isRowReplaceFromAbsent(j);
            bool const incomingEligible = !sHasDisallowed && ((sFlags & kRowFlagFirstRow) == 0);

            auto it = tailRowByKey.find(key);
            bool canFold = (it != tailRowByKey.end()) && incomingEligible;
            if (canFold && sHasRequestDone)
            {
                auto lastIt = lastOutputRowByHandle.find(h);
                if (lastIt != lastOutputRowByHandle.end() && lastIt->second > it->second)
                {
                    // Another output row for the same handle already follows the fold target;
                    // folding REQUEST_DONE backwards would place it before that later row.
                    canFold = false;
                }
            }

            if (canFold)
            {
                foldTarget[j] = it->second;
                ++foldedCount;
                if (sHasRequestDone)
                {
                    foldedReqDoneSrcIdxByHandle[h] = j;
                }
                if (sTerminal)
                {
                    tailRowByKey.erase(it);
                }
            }
            else
            {
                // This src row is emitted as its own output row at logical index (n1 + j).
                // If an earlier src row folded REQUEST_DONE for this same handle into an earlier
                // target row, undo that fold so REQUEST_DONE is never emitted before this row.
                if (auto reqDoneIt = foldedReqDoneSrcIdxByHandle.find(h);
                    reqDoneIt != foldedReqDoneSrcIdxByHandle.end())
                {
                    uint32_t const prevJ = reqDoneIt->second;
                    if (foldTarget[prevJ] != kNoFold)
                    {
                        foldTarget[prevJ] = kNoFold;
                        --foldedCount;
                    }
                    foldedReqDoneSrcIdxByHandle.erase(reqDoneIt);
                }
                lastOutputRowByHandle[h] = n1 + j;

                // Determine whether subsequent pure-decode rows for the same (handle, seq) may
                // fold into this emitted row.
                if (!sTerminal && !sHasDisallowed)
                {
                    tailRowByKey[key] = n1 + j;
                }
                else
                {
                    tailRowByKey.erase(key);
                }
            }
        }
    }

    uint32_t const finalRows = static_cast<uint32_t>(rawTotalRows - static_cast<uint64_t>(foldedCount));
    if (maxRows > 0 && finalRows > maxRows)
    {
        return false;
    }

    // Estimate resulting byte size conservatively against maxBytes (and protobuf's 2 GiB INT_MAX
    // wire limit) before mutating `dst`.
    constexpr size_t kProtobufFramingMargin = 128;
    constexpr size_t kProtobufHardMaxBytes = static_cast<size_t>(std::numeric_limits<int>::max());
    size_t const effectiveMaxBytes
        = (maxBytes > 0) ? std::min(static_cast<size_t>(maxBytes), kProtobufHardMaxBytes) : kProtobufHardMaxBytes;
    {
        size_t padBytes = 0;
        auto addOptionalRowPad = [&](std::string const& d, std::string const& s, size_t elemBytes)
        {
            if (d.empty() != s.empty())
            {
                padBytes += static_cast<size_t>(d.empty() ? n1 : n2) * elemBytes;
            }
        };
        addOptionalRowPad(dst.seq(), src.seq(), 4);
        addOptionalRowPad(dst.stop_index(), src.stop_index(), 4);
        addOptionalRowPad(dst.replace_from(), src.replace_from(), 4);
        addOptionalRowPad(dst.cum_logprob(), src.cum_logprob(), 8);
        addOptionalRowPad(dst.decoding_iter(), src.decoding_iter(), 4);
        addOptionalRowPad(dst.cached_tokens(), src.cached_tokens(), 4);
        addOptionalRowPad(dst.avg_decoded_tokens_per_iter(), src.avg_decoded_tokens_per_iter(), 4);

        if (!dst.extra_index().empty() || !src.extra_index().empty() || src.extras_size() > 0)
        {
            if (dst.extra_index().empty())
            {
                padBytes += static_cast<size_t>(n1) * 4;
            }
            if (src.extra_index().empty())
            {
                padBytes += static_cast<size_t>(n2) * 4;
            }
        }
        if (!dst.lp_sampled().empty() || !src.lp_sampled().empty())
        {
            if (dst.lp_sampled().empty())
            {
                padBytes += static_cast<size_t>(t1) * 4;
            }
            if (src.lp_sampled().empty())
            {
                padBytes += static_cast<size_t>(t2) * 4;
            }
        }
        if (!dst.lp_rank().empty() || !src.lp_rank().empty())
        {
            if (dst.lp_rank().empty())
            {
                padBytes += static_cast<size_t>(t1) * 4;
            }
            if (src.lp_rank().empty())
            {
                padBytes += static_cast<size_t>(t2) * 4;
            }
        }
        if (!dst.lp_topk_offsets().empty() || !src.lp_topk_offsets().empty())
        {
            if (dst.lp_topk_offsets().empty())
            {
                padBytes += (static_cast<size_t>(t1) + 1) * 4;
            }
            if (src.lp_topk_offsets().empty())
            {
                padBytes += static_cast<size_t>(t2) * 4;
            }
        }

        // Reserve margin for protobuf field tags, varint length growth, and outer ServerMessage framing.
        size_t const dstSz = dst.ByteSizeLong();
        size_t const srcSz = src.ByteSizeLong();
        if (dstSz > effectiveMaxBytes || srcSz > effectiveMaxBytes - dstSz
            || padBytes > effectiveMaxBytes - dstSz - srcSz
            || kProtobufFramingMargin > effectiveMaxBytes - dstSz - srcSz - padBytes)
        {
            return false;
        }
    }

    // Header updates (shared by both append-only and folded paths).
    if (dst.iter_first() == 0)
    {
        dst.set_iter_first(src.iter_first());
    }
    else if (src.iter_first() != 0)
    {
        dst.set_iter_first(std::min(dst.iter_first(), src.iter_first()));
    }
    dst.set_iter_last(std::max(dst.iter_last(), src.iter_last()));
    dst.set_emit_time_ns(std::max(dst.emit_time_ns(), src.emit_time_ns()));

    double const nanD = std::numeric_limits<double>::quiet_NaN();
    uint64_t nanDBits = 0;
    std::memcpy(&nanDBits, &nanD, sizeof(nanDBits));
    float const nanF = std::numeric_limits<float>::quiet_NaN();
    uint32_t nanFBits = 0;
    std::memcpy(&nanFBits, &nanF, sizeof(nanFBits));

    if (foldedCount == 0)
    {
        // Fast append-only path: no rows folded, columns concatenate directly without row reindexing.
        dst.set_n_rows(n1 + n2);

        dst.mutable_handle()->append(src.handle());
        dst.mutable_finish()->append(src.finish());
        dst.mutable_row_flags()->append(src.row_flags());
        appendCsrOffsets(*dst.mutable_token_offsets(), src.token_offsets());
        dst.mutable_tokens()->append(src.tokens());

        auto padOptionalCol = [](std::string& col, uint32_t count, size_t elemBytes, uint64_t defaultVal)
        {
            if (elemBytes == 4 && defaultVal != 0)
            {
                padRepeatLE<uint32_t>(col, count, static_cast<uint32_t>(defaultVal));
            }
            else if (elemBytes == 8 && defaultVal != 0)
            {
                padRepeatLE<uint64_t>(col, count, defaultVal);
            }
            else
            {
                padZeroBytes(col, static_cast<size_t>(count) * elemBytes);
            }
        };

        auto mergeOptionalRowCol
            = [n1, n2, &padOptionalCol](std::string* d, std::string const& s, size_t elemBytes, uint64_t defaultVal)
        {
            if (d->empty() && s.empty())
            {
                return;
            }
            if (d->empty())
            {
                padOptionalCol(*d, n1, elemBytes, defaultVal);
            }
            if (s.empty())
            {
                padOptionalCol(*d, n2, elemBytes, defaultVal);
            }
            else
            {
                d->append(s);
            }
        };

        mergeOptionalRowCol(dst.mutable_seq(), src.seq(), 4, 0U);
        mergeOptionalRowCol(dst.mutable_stop_index(), src.stop_index(), 4, kNoStopIndexU32);
        mergeOptionalRowCol(dst.mutable_replace_from(), src.replace_from(), 4, kNoReplaceFrom);
        mergeOptionalRowCol(dst.mutable_cum_logprob(), src.cum_logprob(), 8, nanDBits);
        mergeOptionalRowCol(dst.mutable_decoding_iter(), src.decoding_iter(), 4, 0U);
        mergeOptionalRowCol(dst.mutable_cached_tokens(), src.cached_tokens(), 4, 0U);
        mergeOptionalRowCol(dst.mutable_avg_decoded_tokens_per_iter(), src.avg_decoded_tokens_per_iter(), 4, nanFBits);

        uint32_t const baseExtra = static_cast<uint32_t>(dst.extras_size());
        if (!dst.extra_index().empty() || !src.extra_index().empty() || src.extras_size() > 0)
        {
            if (dst.extra_index().empty())
            {
                padRepeatLE<uint32_t>(*dst.mutable_extra_index(), n1, kNoExtraIndex);
            }
            if (src.extra_index().empty())
            {
                padRepeatLE<uint32_t>(*dst.mutable_extra_index(), n2, kNoExtraIndex);
            }
            else
            {
                auto* dIdx = dst.mutable_extra_index();
                dIdx->reserve(dIdx->size() + src.extra_index().size());
                size_t const count = src.extra_index().size() / 4;
                for (size_t i = 0; i < count; ++i)
                {
                    uint32_t const v = readLE<uint32_t>(src.extra_index().data() + i * 4);
                    appendLE<uint32_t>(*dIdx, (v == kNoExtraIndex) ? kNoExtraIndex : (v + baseExtra));
                }
            }
            for (auto const& ex : src.extras())
            {
                *dst.add_extras() = ex;
            }
        }

        bool const hasLp = !dst.lp_sampled().empty() || !src.lp_sampled().empty();
        if (hasLp)
        {
            if (dst.lp_sampled().empty() && t1 > 0)
            {
                padRepeatLE<uint32_t>(*dst.mutable_lp_sampled(), t1, nanFBits);
            }
            if (src.lp_sampled().empty() && t2 > 0)
            {
                padRepeatLE<uint32_t>(*dst.mutable_lp_sampled(), t2, nanFBits);
            }
            else
            {
                dst.mutable_lp_sampled()->append(src.lp_sampled());
            }
        }

        bool const hasRank = !dst.lp_rank().empty() || !src.lp_rank().empty();
        if (hasRank)
        {
            if (dst.lp_rank().empty() && t1 > 0)
            {
                padZeroBytes(*dst.mutable_lp_rank(), static_cast<size_t>(t1) * 4);
            }
            if (src.lp_rank().empty() && t2 > 0)
            {
                padZeroBytes(*dst.mutable_lp_rank(), static_cast<size_t>(t2) * 4);
            }
            else
            {
                dst.mutable_lp_rank()->append(src.lp_rank());
            }
        }

        bool const hasTopk = !dst.lp_topk_offsets().empty() || !src.lp_topk_offsets().empty();
        if (hasTopk)
        {
            if (dst.lp_topk_offsets().empty())
            {
                padZeroBytes(*dst.mutable_lp_topk_offsets(), static_cast<size_t>(t1 + 1) * 4);
            }
            if (src.lp_topk_offsets().empty())
            {
                uint32_t const tail = readLE<uint32_t>(dst.lp_topk_offsets().data() + dst.lp_topk_offsets().size() - 4);
                padRepeatLE<uint32_t>(*dst.mutable_lp_topk_offsets(), t2, tail);
            }
            else
            {
                appendCsrOffsets(*dst.mutable_lp_topk_offsets(), src.lp_topk_offsets());
                dst.mutable_lp_topk_ids()->append(src.lp_topk_ids());
                dst.mutable_lp_topk_logprobs()->append(src.lp_topk_logprobs());
            }
        }
    }
    else
    {
        // Folded rebuild path: group folded src rows by target row (dst index in [0, n1) or
        // earlier non-folded src index in [n1, n1 + n2)) so every emitted row places its own tokens
        // followed immediately by all folded src tokens (preserving CSR contiguity and exact
        // per-token logprob alignment for all non-folded rows).
        std::vector<std::vector<uint32_t>> foldedByTarget(static_cast<size_t>(n1) + static_cast<size_t>(n2));
        for (uint32_t j = 0; j < n2; ++j)
        {
            if (foldTarget[j] != kNoFold)
            {
                foldedByTarget[foldTarget[j]].push_back(j);
            }
        }

        bool const outHasSeq = dstView.hasSeq || srcView.hasSeq;
        bool const outHasStopIndex = dstView.hasStopIndex || srcView.hasStopIndex;
        bool const outHasReplaceFrom = dstView.hasReplaceFrom || srcView.hasReplaceFrom;
        bool const outHasCumLogprob = dstView.hasCumLogprob || srcView.hasCumLogprob;
        bool const outHasDecodingIter = dstView.hasDecodingIter || srcView.hasDecodingIter;
        bool const outHasCachedTokens = dstView.hasCachedTokens || srcView.hasCachedTokens;
        bool const outHasExtra
            = dstView.hasExtraIndex || srcView.hasExtraIndex || dst.extras_size() > 0 || src.extras_size() > 0;
        bool const outHasAvgDecoded = dstView.hasAvgDecoded || srcView.hasAvgDecoded;
        bool const outHasLpSampled = dstView.hasLpSampled || srcView.hasLpSampled;
        bool const outHasLpRank = dstView.hasLpRank || srcView.hasLpRank;
        bool const outHasLpTopk = (dstView.hasLpTopk || srcView.hasLpTopk) && (t1 + t2 > 0);

        uint32_t const totalTokens = t1 + t2;
        uint32_t const baseExtra = static_cast<uint32_t>(dst.extras_size());

        std::string newHandle;
        std::string newFinish;
        std::string newRowFlags;
        std::string newTokenOffsets;
        std::string newTokens;
        std::string newSeq;
        std::string newStopIndex;
        std::string newReplaceFrom;
        std::string newCumLogprob;
        std::string newDecodingIter;
        std::string newCachedTokens;
        std::string newExtraIndex;
        std::string newAvgDecoded;
        std::string newLpSampled;
        std::string newLpRank;
        std::string newLpTopkOffsets;
        std::string newLpTopkIds;
        std::string newLpTopkLogprobs;

        newHandle.reserve(static_cast<size_t>(finalRows) * 8);
        newFinish.reserve(static_cast<size_t>(finalRows));
        newRowFlags.reserve(static_cast<size_t>(finalRows) * 2);
        newTokenOffsets.reserve((static_cast<size_t>(finalRows) + 1) * 4);
        newTokens.reserve(static_cast<size_t>(totalTokens) * 4);
        appendLE<uint32_t>(newTokenOffsets, 0U);

        if (outHasSeq)
        {
            newSeq.reserve(static_cast<size_t>(finalRows) * 4);
        }
        if (outHasStopIndex)
        {
            newStopIndex.reserve(static_cast<size_t>(finalRows) * 4);
        }
        if (outHasReplaceFrom)
        {
            newReplaceFrom.reserve(static_cast<size_t>(finalRows) * 4);
        }
        if (outHasCumLogprob)
        {
            newCumLogprob.reserve(static_cast<size_t>(finalRows) * 8);
        }
        if (outHasDecodingIter)
        {
            newDecodingIter.reserve(static_cast<size_t>(finalRows) * 4);
        }
        if (outHasCachedTokens)
        {
            newCachedTokens.reserve(static_cast<size_t>(finalRows) * 4);
        }
        if (outHasExtra)
        {
            newExtraIndex.reserve(static_cast<size_t>(finalRows) * 4);
        }
        if (outHasAvgDecoded)
        {
            newAvgDecoded.reserve(static_cast<size_t>(finalRows) * 4);
        }
        if (outHasLpSampled && totalTokens > 0)
        {
            newLpSampled.reserve(static_cast<size_t>(totalTokens) * 4);
        }
        if (outHasLpRank && totalTokens > 0)
        {
            newLpRank.reserve(static_cast<size_t>(totalTokens) * 4);
        }
        if (outHasLpTopk)
        {
            newLpTopkOffsets.reserve((static_cast<size_t>(totalTokens) + 1) * 4);
            appendLE<uint32_t>(newLpTopkOffsets, 0U);
            newLpTopkIds.reserve(dst.lp_topk_ids().size() + src.lp_topk_ids().size());
            newLpTopkLogprobs.reserve(dst.lp_topk_logprobs().size() + src.lp_topk_logprobs().size());
        }

        uint32_t tokenCursor = 0;
        uint32_t topkCandCursor = 0;

        auto appendTokenSlice = [&](FrameColumnsView const& view, uint32_t tokStart, uint32_t tokEnd)
        {
            uint32_t const count = tokEnd - tokStart;
            if (count == 0)
            {
                return;
            }
            newTokens.append(
                view.frame->tokens().data() + static_cast<size_t>(tokStart) * 4, static_cast<size_t>(count) * 4);
            if (outHasLpSampled)
            {
                if (view.hasLpSampled)
                {
                    newLpSampled.append(view.frame->lp_sampled().data() + static_cast<size_t>(tokStart) * 4,
                        static_cast<size_t>(count) * 4);
                }
                else
                {
                    padRepeatLE<uint32_t>(newLpSampled, count, nanFBits);
                }
            }
            if (outHasLpRank)
            {
                if (view.hasLpRank)
                {
                    newLpRank.append(view.frame->lp_rank().data() + static_cast<size_t>(tokStart) * 4,
                        static_cast<size_t>(count) * 4);
                }
                else
                {
                    padZeroBytes(newLpRank, static_cast<size_t>(count) * 4);
                }
            }
            if (outHasLpTopk)
            {
                if (view.hasLpTopk)
                {
                    uint32_t const c0
                        = readLE<uint32_t>(view.frame->lp_topk_offsets().data() + static_cast<size_t>(tokStart) * 4);
                    uint32_t const cEnd
                        = readLE<uint32_t>(view.frame->lp_topk_offsets().data() + static_cast<size_t>(tokEnd) * 4);
                    for (uint32_t t = tokStart + 1; t <= tokEnd; ++t)
                    {
                        uint32_t const ct
                            = readLE<uint32_t>(view.frame->lp_topk_offsets().data() + static_cast<size_t>(t) * 4);
                        appendLE<uint32_t>(newLpTopkOffsets, topkCandCursor + (ct - c0));
                    }
                    uint32_t const nCands = cEnd - c0;
                    if (nCands > 0)
                    {
                        newLpTopkIds.append(view.frame->lp_topk_ids().data() + static_cast<size_t>(c0) * 4,
                            static_cast<size_t>(nCands) * 4);
                        newLpTopkLogprobs.append(view.frame->lp_topk_logprobs().data() + static_cast<size_t>(c0) * 4,
                            static_cast<size_t>(nCands) * 4);
                        topkCandCursor += nCands;
                    }
                }
                else
                {
                    padRepeatLE<uint32_t>(newLpTopkOffsets, count, topkCandCursor);
                }
            }
            tokenCursor += count;
        };

        auto emitMergedRow = [&](FrameColumnsView const& baseView, uint32_t rowIdx,
                                 std::vector<uint32_t> const& foldedChildren, uint32_t extraOffset)
        {
            uint8_t fin = baseView.finish(rowIdx);
            uint16_t flags = baseView.rowFlags(rowIdx);
            uint32_t stopIdx = baseView.stopIndexU32(rowIdx);
            uint32_t decIter = baseView.decodingIter(rowIdx);
            uint32_t cached = baseView.cachedTokens(rowIdx);
            uint32_t avgBits = baseView.avgDecodedBits(rowIdx, nanFBits);

            appendTokenSlice(baseView, baseView.tokenStart(rowIdx), baseView.tokenEnd(rowIdx));
            for (uint32_t const child : foldedChildren)
            {
                appendTokenSlice(srcView, srcView.tokenStart(child), srcView.tokenEnd(child));
                uint8_t const cFin = srcView.finish(child);
                if (cFin != static_cast<uint8_t>(pb::FINISH_REASON_NOT_FINISHED))
                {
                    fin = cFin;
                    stopIdx = srcView.stopIndexU32(child);
                }
                flags |= static_cast<uint16_t>(srcView.rowFlags(child) & (kRowFlagSeqFinal | kRowFlagRequestDone));
                decIter = std::max(decIter, srcView.decodingIter(child));
                cached = std::max(cached, srcView.cachedTokens(child));
                uint32_t const cAvg = srcView.avgDecodedBits(child, nanFBits);
                if (isValidAvgDecodedBits(cAvg))
                {
                    avgBits = cAvg;
                }
            }

            appendLE<uint64_t>(newHandle, baseView.handle(rowIdx));
            newFinish.push_back(static_cast<char>(fin));
            appendLE<uint16_t>(newRowFlags, flags);
            appendLE<uint32_t>(newTokenOffsets, tokenCursor);
            if (outHasSeq)
            {
                appendLE<uint32_t>(newSeq, baseView.seq(rowIdx));
            }
            if (outHasStopIndex)
            {
                appendLE<uint32_t>(newStopIndex, stopIdx);
            }
            if (outHasReplaceFrom)
            {
                appendLE<uint32_t>(newReplaceFrom, baseView.replaceFrom(rowIdx));
            }
            if (outHasCumLogprob)
            {
                appendLE<uint64_t>(newCumLogprob, baseView.cumLogprobBits(rowIdx, nanDBits));
            }
            if (outHasDecodingIter)
            {
                appendLE<uint32_t>(newDecodingIter, decIter);
            }
            if (outHasCachedTokens)
            {
                appendLE<uint32_t>(newCachedTokens, cached);
            }
            if (outHasExtra)
            {
                uint32_t const exIdx = baseView.extraIndex(rowIdx);
                appendLE<uint32_t>(newExtraIndex, (exIdx == kNoExtraIndex) ? kNoExtraIndex : (exIdx + extraOffset));
            }
            if (outHasAvgDecoded)
            {
                appendLE<uint32_t>(newAvgDecoded, avgBits);
            }
        };

        // 1. Emit all dst rows (applying folded src rows onto their matching dst tail rows).
        for (uint32_t i = 0; i < n1; ++i)
        {
            emitMergedRow(dstView, i, foldedByTarget[i], /*extraOffset=*/0U);
        }

        // 2. Emit all non-folded src rows in original order (applying any within-src folded
        //    children onto their parent src row, and remapping extra_index by +baseExtra).
        for (uint32_t j = 0; j < n2; ++j)
        {
            if (foldTarget[j] != kNoFold)
            {
                continue;
            }
            emitMergedRow(srcView, j, foldedByTarget[static_cast<size_t>(n1) + static_cast<size_t>(j)], baseExtra);
        }

        // Append src.extras[] verbatim (folded src rows had no extras, so all src extras remain
        // referenced 1:1 by the non-folded src rows with offset +baseExtra).
        for (auto const& ex : src.extras())
        {
            *dst.add_extras() = ex;
        }

        dst.set_n_rows(finalRows);
        dst.set_handle(std::move(newHandle));
        dst.set_finish(std::move(newFinish));
        dst.set_row_flags(std::move(newRowFlags));
        dst.set_token_offsets(std::move(newTokenOffsets));
        dst.set_tokens(std::move(newTokens));
        if (outHasSeq)
        {
            dst.set_seq(std::move(newSeq));
        }
        if (outHasStopIndex)
        {
            dst.set_stop_index(std::move(newStopIndex));
        }
        if (outHasReplaceFrom)
        {
            dst.set_replace_from(std::move(newReplaceFrom));
        }
        if (outHasCumLogprob)
        {
            dst.set_cum_logprob(std::move(newCumLogprob));
        }
        if (outHasDecodingIter)
        {
            dst.set_decoding_iter(std::move(newDecodingIter));
        }
        if (outHasCachedTokens)
        {
            dst.set_cached_tokens(std::move(newCachedTokens));
        }
        if (outHasExtra)
        {
            dst.set_extra_index(std::move(newExtraIndex));
        }
        if (outHasAvgDecoded)
        {
            dst.set_avg_decoded_tokens_per_iter(std::move(newAvgDecoded));
        }
        if (outHasLpSampled && totalTokens > 0)
        {
            dst.set_lp_sampled(std::move(newLpSampled));
        }
        if (outHasLpRank && totalTokens > 0)
        {
            dst.set_lp_rank(std::move(newLpRank));
        }
        if (outHasLpTopk)
        {
            dst.set_lp_topk_offsets(std::move(newLpTopkOffsets));
            dst.set_lp_topk_ids(std::move(newLpTopkIds));
            dst.set_lp_topk_logprobs(std::move(newLpTopkLogprobs));
        }
    }

    // Piggybacks
    for (auto const& ack : src.acks())
    {
        *dst.add_acks() = ack;
    }
    for (auto const& st : src.iteration_stats())
    {
        *dst.add_iteration_stats() = st;
    }
    for (auto const& ld : src.lora_set_changed())
    {
        *dst.add_lora_set_changed() = ld;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Shared Server State (all gRPC callback threads <-> Python via nanobind)
// ---------------------------------------------------------------------------

class SessionReactor;
class UnaryCallReactor;
class ServerStreamReactor;
class ClientStreamReactor;
class HealthWatchReactor;

struct EventItem
{
    EventKind kind = EventKind::kSessionOpened;
    uint64_t id = 0;
    std::string method;
    std::string payload;
    std::vector<std::pair<std::string, std::string>> metadata;
};

struct OutboundSessionMsg
{
    std::string serialized;
    bool isFrame = false;
    bool isEngineDead = false;
    uint64_t frameSeq = 0;
    size_t byteSize = 0;
};

// Lock hierarchy invariant (NEVER violate):
//   1. `SharedState::mutex` protects server-wide registries (`sessions`, `unaryCalls`,
//      `serverStreams`, `clientStreams`, `healthWatchers`), inbound event queues
//      (`sessionEvents`, `controlEvents`, `pausedSessionReaders`, `pausedClientStreamReaders`),
//      and health/load snapshots.
//   2. `SessionSlot::mu` protects all per-session hot-path state (outbox, unacked/encoding byte
//      accounting, coalescing/backpressure limits, stall timer, reactor lifecycle flags, and
//      in-flight write state).
//   3. Strict ordering: NEVER hold `slot->mu` while acquiring `SharedState::mutex` (and NEVER hold
//      `SharedState::mutex` while invoking `StartWrite` / `StartRead` / `Finish` / `TryCancel` /
//      frame coalescing). Callers that need both (lookup, sweep, shutdown) first acquire
//      `SharedState::mutex` ONLY to snapshot `std::shared_ptr<SessionSlot>` (or update registries /
//      event queues), release `SharedState::mutex`, and THEN acquire each `slot->mu` individually.
//      Events produced under `slot->mu` are staged in local variables and pushed into
//      `SharedState::sessionEvents` under `SharedState::mutex` AFTER releasing `slot->mu`.
struct SessionSlot
{
    std::mutex mu;
    uint64_t streamId = 0;
    SessionReactor* reactor = nullptr;
    std::deque<OutboundSessionMsg> outbox;
    size_t outboxBytes = 0;
    // Serialized ServerMessage payloads (frames) that failed to write or remained unsent in
    // outbox when the session aborted/disconnected, preserved until Python drains them to
    // release undelivered CONTEXT_DONE handoffs (session.proto:17-20).
    std::vector<std::string> unsentMessages;

    // Backpressure & coalescing limits configured by Python after SessionOpen
    uint32_t maxRowsPerFrame = 1024;
    uint32_t maxFrameBytes = 16 * 1024 * 1024;
    uint32_t mergeUnconsumedFrames = 4;
    uint64_t mergeUnconsumedBytes = 4 * 1024 * 1024;
    uint64_t hardUnconsumedBytes = 128ULL * 1024 * 1024;
    uint32_t stallTimeoutMs = 30000;

    uint64_t emittedFrameSeq = 0;
    uint64_t consumedFrameSeq = 0;
    std::deque<std::pair<uint64_t, size_t>> unackedFrames;
    size_t unackedBytes = 0;
    size_t encodingBytes = 0;
    uint64_t stallSinceNs = 0;

    bool acceptedSent = false;
    bool closing = false;
    bool finishWithStatus = false;
    bool drainOutboxBeforeFinish = false;
    Status finishStatus = Status::OK;
    bool detached = false;
};

struct SharedState
{
    std::mutex mutex;
    std::condition_variable eventCv;
    std::condition_variable controlCv;

    std::deque<EventItem> sessionEvents;
    size_t sessionEventsBytes = 0;
    std::deque<EventItem> controlEvents;
    size_t controlEventsBytes = 0;

    // Reactors whose StartRead() was paused due to inbound event queue backpressure.
    // Resumed in takeSessionEvents() / takeControlEvents() once queues drain below low-water mark.
    // Entries are held via addHold() while queued so OnDone() cannot delete a reactor while
    // takeSessionEvents() snapshots the list and acquires each session's slot->mu outside mutex.
    std::vector<SessionReactor*> pausedSessionReaders;
    std::vector<ClientStreamReactor*> pausedClientStreamReaders;

    std::unordered_map<uint64_t, std::shared_ptr<SessionSlot>> sessions;
    std::unordered_map<uint64_t, UnaryCallReactor*> unaryCalls;
    std::unordered_map<uint64_t, ServerStreamReactor*> serverStreams;
    std::unordered_map<uint64_t, ClientStreamReactor*> clientStreams;
    std::vector<HealthWatchReactor*> healthWatchers;

    uint64_t nextId = 1;
    std::atomic<bool> stopped{false};
    // Sticky engine-dead flag: set on HEALTH_STATE_DEAD or ENGINE_DEAD notice so SessionReactor
    // bypasses slow-consumer backpressure and flushes terminal ERROR(ENGINE_DEAD) rows and the
    // ENGINE_DEAD SessionNotice even past hardUnconsumedBytes / stallTimeoutMs.
    std::atomic<bool> engineDead{false};

    // Fast-path C++ snapshots so Health and GetLoad RPCs can be answered without acquiring the Python GIL.
    int healthState = static_cast<int>(pb::HEALTH_STATE_STARTING);
    bool healthExecutorOk = false;
    std::string healthMessage;
    std::string healthTransferBackend;
    uint32_t activeHandoffs = 0;
    std::string cachedLoadBytes; // serialized pb::LoadInfo (optional; empty -> delegate to Python)
    uint64_t cachedLoadUpdatedSteadyNs = 0;

    std::string grpcCoreAffinity;
    size_t maxSendMsgBytes = static_cast<size_t>(kMaxGrpcMessageBytes);
    size_t serverStreamMaxOutboxBytes = kServerStreamMaxOutboxBytes;
    std::atomic<uint64_t> coalescedFrameCount{0};
};

void pushSessionEventLocked(SharedState& state, EventItem&& ev)
{
    state.sessionEventsBytes += ev.payload.size();
    state.sessionEvents.push_back(std::move(ev));
}

void pushControlEventLocked(SharedState& state, EventItem&& ev)
{
    state.controlEventsBytes += ev.payload.size();
    state.controlEvents.push_back(std::move(ev));
}

bool isSessionQueueBackpressuredLocked(SharedState const& state)
{
    return state.sessionEvents.size() >= kMaxInboundEvents || state.sessionEventsBytes >= kMaxInboundBytes;
}

bool isControlQueueBackpressuredLocked(SharedState const& state)
{
    return state.controlEvents.size() >= kMaxInboundEvents || state.controlEventsBytes >= kMaxInboundBytes;
}

// Enqueue one or more session events into SharedState::sessionEvents under SharedState::mutex
// (MUST NOT be called while holding any SessionSlot::mu).
void emitSessionEvent(SharedState& state, EventItem&& ev)
{
    {
        std::lock_guard lock(state.mutex);
        pushSessionEventLocked(state, std::move(ev));
    }
    state.eventCv.notify_one();
}

void emitSessionEvents(SharedState& state, std::vector<EventItem>& events)
{
    if (events.empty())
    {
        return;
    }
    {
        std::lock_guard lock(state.mutex);
        for (auto& ev : events)
        {
            pushSessionEventLocked(state, std::move(ev));
        }
    }
    events.clear();
    state.eventCv.notify_one();
}

// Base class providing reference-counted lifetime holds for ServerGenericBidiReactor subclasses.
// Starts with a hold count of 1 (owned by gRPC until OnDone() calls removeHold()).
class RefCountedReactor : public grpc::ServerGenericBidiReactor
{
public:
    void addHold() noexcept
    {
        mHolds.fetch_add(1, std::memory_order_relaxed);
    }

    void removeHold() noexcept
    {
        if (mHolds.fetch_sub(1, std::memory_order_acq_rel) == 1)
        {
            delete this;
        }
    }

protected:
    ~RefCountedReactor() override = default;

private:
    std::atomic<uint32_t> mHolds{1};
};

// RAII hold guard keeping a refcounted reactor alive across a gRPC callback or external call
// so synchronous OnDone() -> removeHold() cannot delete the reactor while caller code still runs.
class ReactorHoldGuard
{
public:
    explicit ReactorHoldGuard(RefCountedReactor* r) noexcept
        : mReactor(r)
    {
        if (mReactor != nullptr)
        {
            mReactor->addHold();
        }
    }

    ~ReactorHoldGuard() noexcept
    {
        if (mReactor != nullptr)
        {
            mReactor->removeHold();
        }
    }

    ReactorHoldGuard(ReactorHoldGuard const&) = delete;
    ReactorHoldGuard& operator=(ReactorHoldGuard const&) = delete;

private:
    RefCountedReactor* mReactor;
};

void stashUnsentOutboxLocked(SessionSlot& slot)
{
    while (!slot.outbox.empty())
    {
        auto item = std::move(slot.outbox.front());
        slot.outbox.pop_front();
        if (item.isFrame && !item.serialized.empty())
        {
            slot.unsentMessages.push_back(std::move(item.serialized));
        }
    }
    slot.outboxBytes = 0;
}

// Extract unsent frame messages into EventItems while holding slot.mu (caller flushes them to
// SharedState::sessionEvents AFTER releasing slot.mu).
void collectSessionUnsentEventsLocked(SessionSlot& slot, std::vector<EventItem>& outEvents)
{
    stashUnsentOutboxLocked(slot);
    if (slot.unsentMessages.empty())
    {
        return;
    }
    for (auto& msg : slot.unsentMessages)
    {
        EventItem ev;
        ev.kind = EventKind::kSessionUnsentFrame;
        ev.id = slot.streamId;
        ev.payload = std::move(msg);
        outEvents.push_back(std::move(ev));
    }
    slot.unsentMessages.clear();
}

// Common admission/enqueue helper shared by UnaryCallReactor::OnReadDone and
// ServerStreamReactor::OnReadDone. Must be called WITH state.mutex held.
// On success: assigns *callId, inserts reactor into registry, pushes control event, returns true.
// On rejection: sets *finished = true, populates *finishNow / *finishStatus, returns false.
template <typename ReactorT>
bool tryEnqueueControlCallOpenLocked(SharedState& state, ReactorT* reactor,
    std::unordered_map<uint64_t, ReactorT*>& registry, EventKind kind, std::string const& method, std::string&& reqData,
    std::vector<std::pair<std::string, std::string>>& metadata, bool cancelled, char const* cancelledMsg,
    bool* finished, bool* registered, uint64_t* callId, bool* finishNow, Status* finishStatus)
{
    if (*finished)
    {
        return false;
    }
    if (cancelled)
    {
        *finished = true;
        *finishNow = true;
        *finishStatus = Status(StatusCode::CANCELLED, cancelledMsg);
        return false;
    }
    if (state.stopped.load(std::memory_order_relaxed))
    {
        *finished = true;
        *finishNow = true;
        *finishStatus = Status(StatusCode::UNAVAILABLE, "server stopped");
        return false;
    }
    if (isControlQueueBackpressuredLocked(state))
    {
        *finished = true;
        *finishNow = true;
        *finishStatus = Status(StatusCode::RESOURCE_EXHAUSTED, "control queue overloaded");
        return false;
    }
    *callId = state.nextId++;
    *registered = true;
    registry[*callId] = reactor;
    EventItem ev;
    ev.kind = kind;
    ev.id = *callId;
    ev.method = method;
    ev.payload = std::move(reqData);
    ev.metadata = std::move(metadata);
    pushControlEventLocked(state, std::move(ev));
    return true;
}

// ---------------------------------------------------------------------------
// Fast-path Health Watch Reactor (grpc.health.v1.Health/Watch, zero GIL)
// ---------------------------------------------------------------------------

class HealthWatchReactor final : public RefCountedReactor
{
public:
    explicit HealthWatchReactor(std::shared_ptr<SharedState> state)
        : mState(std::move(state))
    {
        ReactorHoldGuard guard(this);
        StartRead(&mReqBuf);
    }

    void OnReadDone(bool ok) override
    {
        ReactorHoldGuard guard(this);
        if (!ok)
        {
            finishOnReadError(Status::OK);
            return;
        }
        hpb::HealthCheckRequest req;
        if (!parseFromBuffer(mReqBuf, &req))
        {
            finishOnReadError(Status(StatusCode::INVALID_ARGUMENT, "invalid HealthCheckRequest"));
            return;
        }
        mService = req.service();
        bool shouldWrite = false;
        bool shouldFinish = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mReading = false;
            if (mFinished)
            {
                return;
            }
            if (mState->stopped.load(std::memory_order_relaxed) || mCancelled || mStopping)
            {
                mFinished = true;
                shouldFinish = true;
                finishSt = mCancelled ? Status(StatusCode::CANCELLED, "watch cancelled") : Status::OK;
            }
            else
            {
                mRegistered = true;
                mState->healthWatchers.push_back(this);
                hpb::HealthCheckResponse::ServingStatus st = hpb::HealthCheckResponse::SERVICE_UNKNOWN;
                mapHealthStatus(mService, mState->healthState, &st);
                mLastSent = st;
                hpb::HealthCheckResponse resp;
                resp.set_status(st);
                mWriteBuf = serializeToBuffer(resp);
                mWriting = true;
                shouldWrite = true;
            }
        }
        if (shouldWrite)
        {
            StartWrite(&mWriteBuf);
        }
        else if (shouldFinish)
        {
            Finish(finishSt);
        }
    }

    void notifyStateLocked(int healthState, std::vector<HealthWatchReactor*>& toWrite)
    {
        if (mFinished || mCancelled || mStopping)
        {
            return;
        }
        hpb::HealthCheckResponse::ServingStatus st = hpb::HealthCheckResponse::SERVICE_UNKNOWN;
        mapHealthStatus(mService, healthState, &st);
        if (st == mLastSent)
        {
            // Cancel any queued intermediate transition (A -> B -> A flap while writing A) so
            // OnWriteDone() does not emit stale status B after reverting back to A.
            mHasPending = false;
            return;
        }
        mPendingStatus = st;
        mHasPending = true;
        if (!mWriting)
        {
            prepareWriteLocked();
            addHold();
            toWrite.push_back(this);
        }
    }

    void startPreparedWrite()
    {
        StartWrite(&mWriteBuf);
    }

    void stopLocked(std::vector<HealthWatchReactor*>& toFinish)
    {
        mStopping = true;
        if (!mReading && !mWriting && !mFinished)
        {
            mFinished = true;
            addHold();
            toFinish.push_back(this);
        }
    }

    void finishOk()
    {
        Finish(Status::OK);
    }

    void OnWriteDone(bool ok) override
    {
        ReactorHoldGuard guard(this);
        bool writeAgain = false;
        bool finishNow = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mWriting = false;
            if (!ok || mCancelled)
            {
                if (!mFinished)
                {
                    mFinished = true;
                    finishNow = true;
                    finishSt = mCancelled ? Status(StatusCode::CANCELLED, "watch cancelled") : Status::OK;
                }
            }
            else if (mHasPending)
            {
                // Flush any queued terminal transition (e.g. NOT_SERVING on shutdown) even if
                // mStopping is already true, then finish with Status::OK on the next OnWriteDone.
                prepareWriteLocked();
                writeAgain = true;
            }
            else if (mStopping)
            {
                if (!mFinished)
                {
                    mFinished = true;
                    finishNow = true;
                    finishSt = Status::OK;
                }
            }
        }
        if (writeAgain)
        {
            StartWrite(&mWriteBuf);
        }
        else if (finishNow)
        {
            Finish(finishSt);
        }
    }

    void OnCancel() override
    {
        ReactorHoldGuard guard(this);
        bool finishNow = false;
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            if (!mReading && !mWriting && !mFinished)
            {
                mFinished = true;
                finishNow = true;
            }
        }
        if (finishNow)
        {
            Finish(Status(StatusCode::CANCELLED, "watch cancelled"));
        }
    }

    void OnDone() override
    {
        {
            std::lock_guard lock(mState->mutex);
            if (mRegistered)
            {
                auto& vec = mState->healthWatchers;
                vec.erase(std::remove(vec.begin(), vec.end(), this), vec.end());
            }
        }
        removeHold();
    }

private:
    void finishOnReadError(Status defaultStatus)
    {
        bool finishNow = false;
        Status finishSt = std::move(defaultStatus);
        {
            std::lock_guard lock(mState->mutex);
            mReading = false;
            if (!mFinished)
            {
                mFinished = true;
                finishNow = true;
                if (mCancelled)
                {
                    finishSt = Status(StatusCode::CANCELLED, "watch cancelled");
                }
            }
        }
        if (finishNow)
        {
            Finish(finishSt);
        }
    }

    void prepareWriteLocked()
    {
        hpb::HealthCheckResponse resp;
        resp.set_status(mPendingStatus);
        mLastSent = mPendingStatus;
        mHasPending = false;
        mWriteBuf = serializeToBuffer(resp);
        mWriting = true;
    }

    std::shared_ptr<SharedState> mState;
    ByteBuffer mReqBuf;
    ByteBuffer mWriteBuf;
    std::string mService;
    hpb::HealthCheckResponse::ServingStatus mLastSent = hpb::HealthCheckResponse::UNKNOWN;
    hpb::HealthCheckResponse::ServingStatus mPendingStatus = hpb::HealthCheckResponse::UNKNOWN;
    bool mReading = true;
    bool mRegistered = false;
    bool mWriting = false;
    bool mHasPending = false;
    bool mCancelled = false;
    bool mStopping = false;
    bool mFinished = false;
};

// ---------------------------------------------------------------------------
// Fast-path Immediate Unary Reactor (e.g. grpc.health.v1.Health/Check, fast Control.Health/GetLoad)
// ---------------------------------------------------------------------------

class ImmediateUnaryReactor final : public RefCountedReactor
{
public:
    explicit ImmediateUnaryReactor(std::function<Status(ByteBuffer const&, ByteBuffer*)> fn)
        : mHandler(std::move(fn))
    {
        ReactorHoldGuard hold(this);
        StartRead(&mReqBuf);
    }

    void OnReadDone(bool ok) override
    {
        ReactorHoldGuard hold(this);
        if (!ok)
        {
            Finish(Status(StatusCode::CANCELLED, "request read failed"));
            return;
        }
        Status st = mHandler(mReqBuf, &mRespBuf);
        if (!st.ok())
        {
            Finish(st);
            return;
        }
        StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
    }

    void OnDone() override
    {
        removeHold();
    }

private:
    std::function<Status(ByteBuffer const&, ByteBuffer*)> mHandler;
    ByteBuffer mReqBuf;
    ByteBuffer mRespBuf;
};

// ---------------------------------------------------------------------------
// SessionService.Stream Bidi Reactor (with C++ coalescing + backpressure)
// ---------------------------------------------------------------------------

class SessionReactor final : public RefCountedReactor
{
public:
    SessionReactor(std::shared_ptr<SharedState> state, grpc::CallbackServerContext* ctx)
        : mState(std::move(state))
        , mSlot(std::make_shared<SessionSlot>())
        , mCtx(ctx)
    {
        maybeApplyGrpcCoreAffinity(mState->grpcCoreAffinity);

        auto meta = extractMetadata(ctx);
        bool finishStopped = false;
        {
            std::lock_guard lock(mState->mutex);
            if (mState->stopped.load(std::memory_order_relaxed))
            {
                mReading = false;
                mFinished = true;
                mCancelEventEmitted = true;
                finishStopped = true;
            }
            else
            {
                // Initialize slot and reactor fields before publishing mSlot into mState->sessions
                // so no other thread can observe mSlot until registration completes.
                mStreamId = mState->nextId++;
                mSlot->streamId = mStreamId;
                mSlot->reactor = this;
                mReading = true;
                ++mReadLaunchDepth;
                addHold();
                mState->sessions[mStreamId] = mSlot;

                EventItem ev;
                ev.kind = EventKind::kSessionOpened;
                ev.id = mStreamId;
                ev.method = std::string(kSessionStreamMethod);
                ev.metadata = std::move(meta);
                pushSessionEventLocked(*mState, std::move(ev));
            }
        }
        if (finishStopped)
        {
            Finish(Status(StatusCode::UNAVAILABLE, "server stopped"));
            return;
        }
        mState->eventCv.notify_one();
        StartRead(&mReadBuf);
        completeReadLaunch();
        removeHold();
    }

    // Resume a StartRead() previously paused by inbound queue backpressure.
    // Must be called WITHOUT mState->mutex or mSlot->mu held after takeSessionEvents() claimed
    // this reactor with addHold() and incremented mReadLaunchDepth.
    void resumePausedRead()
    {
        StartRead(&mReadBuf);
        completeReadLaunch();
        removeHold();
    }

    // Acquire mSlot->mu (NEVER hold mState->mutex while calling this) to claim a previously
    // paused StartRead() for resumption outside locks.
    bool tryClaimPausedRead()
    {
        std::lock_guard slotLock(mSlot->mu);
        if (!mReadPaused || mReading || mReadEof || mFinished || mCancelled || mPendingFinish
            || mState->stopped.load(std::memory_order_relaxed) || mSlot->closing)
        {
            mReadPaused = false;
            return false;
        }
        mReadPaused = false;
        mReading = true;
        ++mReadLaunchDepth;
        addHold();
        return true;
    }

    // Safely cancel the gRPC ServerContext to unwind a flow-control-stalled StartWrite()
    // (must only be called while holding a ReactorHoldGuard / mHolds).
    // Holds mCancellingCount > 0 across cancellation so tryClaimDeferredFinishLocked()
    // cannot invoke Finish() (and therefore gRPC cannot invoke OnDone() and destroy the
    // CallbackServerContext) while cancellation is still in flight.
    // When finishing non-OK, preserves the latched finish status via grpc_call_cancel_with_status().
    void tryCancelContext()
    {
        grpc::CallbackServerContext* ctx = nullptr;
        Status cancelStatus = Status::OK;
        {
            std::lock_guard slotLock(mSlot->mu);
            if (!mFinished && mCtxAlive && mCtx != nullptr)
            {
                ctx = mCtx;
                if (mPendingFinish)
                {
                    cancelStatus = mPendingFinishStatus;
                }
                else if (mSlot && mSlot->finishWithStatus)
                {
                    cancelStatus = mSlot->finishStatus;
                }
                ++mCancellingCount;
            }
        }
        if (ctx == nullptr)
        {
            return;
        }

        struct CancelGuard
        {
            SessionReactor* self;

            ~CancelGuard() noexcept
            {
                bool doFinish = false;
                Status finishSt = Status::OK;
                try
                {
                    {
                        std::lock_guard slotLock(self->mSlot->mu);
                        if (self->mCancellingCount > 0)
                        {
                            --self->mCancellingCount;
                        }
                        self->tryClaimDeferredFinishLocked(&doFinish, &finishSt);
                    }
                    if (doFinish)
                    {
                        self->Finish(finishSt);
                    }
                }
                catch (...)
                {
                    // Guard destructor must not throw while unwinding; swallow unexpected lock errors.
                }
            }
        } cancelGuard{this};

        cancelServerContextWithStatus(ctx, cancelStatus);
    }

    void OnReadDone(bool ok) override
    {
        ReactorHoldGuard guard(this);
        bool finishNow = false;
        Status finishSt = Status::OK;
        bool readAgain = false;

        if (!ok)
        {
            bool emitEof = false;
            {
                std::lock_guard slotLock(mSlot->mu);
                mReading = false;
                mReadEof = true;
                if (mFinished)
                {
                    return;
                }
                if (!mCancelled)
                {
                    emitEof = true;
                }
                maybeLatchFinishOnReadLocked();
                tryClaimDeferredFinishLocked(&finishNow, &finishSt);
            }
            if (emitEof)
            {
                EventItem ev;
                ev.kind = EventKind::kSessionClientEof;
                ev.id = mStreamId;
                emitSessionEvent(*mState, std::move(ev));
            }
            if (finishNow)
            {
                Finish(finishSt);
            }
            return;
        }

        // Peek consumed_frame_seq via zero-allocation wire scan before copying to Python,
        // avoiding full ClientMessage deserialization on every inbound SubmitBatch/CancelBatch/Progress.
        uint64_t progressSeq = 0;
        std::string raw;
        {
            grpc::Slice single;
            if (mReadBuf.TrySingleSlice(&single).ok())
            {
                std::string_view const view(reinterpret_cast<char const*>(single.begin()), single.size());
                progressSeq = peekClientConsumedFrameSeqWire(view);
                raw.assign(view.data(), view.size());
            }
            else
            {
                raw = toString(mReadBuf);
                progressSeq = peekClientConsumedFrameSeqWire(raw);
            }
        }

        bool forwardMsg = false;
        {
            std::lock_guard slotLock(mSlot->mu);
            mReading = false;
            if (progressSeq > 0)
            {
                advanceProgressLocked(*mSlot, progressSeq);
            }
            if (mFinished)
            {
                return;
            }
            if (mCancelled || mPendingFinish || mState->stopped.load(std::memory_order_relaxed) || mSlot->closing)
            {
                maybeLatchFinishOnReadLocked();
                tryClaimDeferredFinishLocked(&finishNow, &finishSt);
            }
            else
            {
                forwardMsg = true;
            }
        }

        if (forwardMsg)
        {
            bool backpressured = false;
            {
                std::lock_guard stateLock(mState->mutex);
                EventItem ev;
                ev.kind = EventKind::kSessionMessage;
                ev.id = mStreamId;
                ev.payload = std::move(raw);
                pushSessionEventLocked(*mState, std::move(ev));
                backpressured = isSessionQueueBackpressuredLocked(*mState);
            }
            mState->eventCv.notify_one();

            if (backpressured)
            {
                bool shouldRegisterPaused = false;
                {
                    std::lock_guard slotLock(mSlot->mu);
                    if (mFinished)
                    {
                        return;
                    }
                    if (mCancelled || mPendingFinish || mState->stopped.load(std::memory_order_relaxed)
                        || mSlot->closing)
                    {
                        maybeLatchFinishOnReadLocked();
                        tryClaimDeferredFinishLocked(&finishNow, &finishSt);
                    }
                    else if (!mReadPaused)
                    {
                        // Pause StartRead() to exert HTTP/2 flow-control backpressure until Python
                        // drains sessionEvents below low-water mark in takeSessionEvents().
                        mReadPaused = true;
                        shouldRegisterPaused = true;
                    }
                }
                if (shouldRegisterPaused)
                {
                    bool resumeImmediately = false;
                    bool serverStopped = false;
                    {
                        std::lock_guard stateLock(mState->mutex);
                        if (mState->stopped.load(std::memory_order_relaxed))
                        {
                            serverStopped = true;
                        }
                        else if (mState->sessions.find(mStreamId) == mState->sessions.end())
                        {
                            // OnDone() already erased this session; never add a stale paused entry.
                        }
                        else if (mState->sessionEvents.size() <= kResumeInboundEvents
                            && mState->sessionEventsBytes <= kResumeInboundBytes)
                        {
                            // Queue already drained while we were releasing stateLock; resume directly.
                            resumeImmediately = true;
                        }
                        else
                        {
                            addHold();
                            mState->pausedSessionReaders.push_back(this);
                        }
                    }
                    if (resumeImmediately)
                    {
                        readAgain = tryClaimPausedRead();
                        if (!readAgain)
                        {
                            // Cancelled / stopped / closed before we could resume: claim finish if ready.
                            std::lock_guard slotLock(mSlot->mu);
                            if (!mFinished)
                            {
                                maybeLatchFinishOnReadLocked();
                                tryClaimDeferredFinishLocked(&finishNow, &finishSt);
                            }
                        }
                    }
                    else if (serverStopped)
                    {
                        std::lock_guard slotLock(mSlot->mu);
                        mReadPaused = false;
                        if (!mFinished)
                        {
                            maybeLatchFinishOnReadLocked();
                            tryClaimDeferredFinishLocked(&finishNow, &finishSt);
                        }
                    }
                }
            }
            else
            {
                std::lock_guard slotLock(mSlot->mu);
                if (mFinished)
                {
                    return;
                }
                if (mCancelled || mPendingFinish || mState->stopped.load(std::memory_order_relaxed) || mSlot->closing)
                {
                    maybeLatchFinishOnReadLocked();
                    tryClaimDeferredFinishLocked(&finishNow, &finishSt);
                }
                else
                {
                    mReading = true;
                    ++mReadLaunchDepth;
                    addHold();
                    readAgain = true;
                }
            }
        }

        if (readAgain)
        {
            StartRead(&mReadBuf);
            completeReadLaunch();
            removeHold();
        }
        else if (finishNow)
        {
            Finish(finishSt);
        }
    }

    // Must be called WITH mSlot->mu held. Returns true while an outbound write or off-lock
    // coalescing batch is active.
    bool isWritingLocked() const noexcept
    {
        return mWriting;
    }

    // Must be called WITH mSlot->mu held. Computes the maximum time a healthy in-flight StartWrite
    // is allowed to finish before TryCancel() is issued on a non-OK close.
    uint64_t nonOkWriteCancelGraceNsLocked() const noexcept
    {
        uint64_t const stallMs = (mSlot && mSlot->stallTimeoutMs > 0)
            ? std::min<uint64_t>(mSlot->stallTimeoutMs, kMaxNonOkWriteCancelGraceMs)
            : kMaxNonOkWriteCancelGraceMs;
        return stallMs * 1000000ULL;
    }

    // Must be called WITH mSlot->mu held. Returns true only when an actual StartWrite() is in flight
    // (not off-lock coalescing) and has exceeded the non-OK write-cancel grace bound.
    bool isInflightWriteStalledLocked(uint64_t currentNs) const noexcept
    {
        if (!mWriting || mWriteStartNs == 0 || currentNs < mWriteStartNs)
        {
            return false;
        }
        return (currentNs - mWriteStartNs) >= nonOkWriteCancelGraceNsLocked();
    }

    // Must be called WITH mSlot->mu held. Called by takeSessionEvents() sweep for closing slots
    // that have a non-OK finishStatus waiting on an in-flight write: once the write stays stuck
    // past the grace bound, requests TryCancel() so the session cannot hang indefinitely.
    // During server stop(), forceImmediateNonOk=true cancels non-OK slots that do not drain
    // their outbox immediately without waiting for the 500ms stall window.
    bool checkClosingStalledWriteLocked(bool* doCancelCtx, bool forceImmediateNonOk = false) const noexcept
    {
        if (mFinished || !mSlot || !mSlot->closing || !mSlot->finishWithStatus || mSlot->finishStatus.ok())
        {
            return false;
        }
        if (mCtxAlive && mCtx != nullptr
            && ((forceImmediateNonOk && !mSlot->drainOutboxBeforeFinish && mWriting)
                || isInflightWriteStalledLocked(steadyNowNs())))
        {
            *doCancelCtx = true;
            return true;
        }
        return false;
    }

    // Must be called WITH mSlot->mu held (and WITHOUT mState->mutex). Evaluates slow-consumer hard
    // byte ceiling and stall timeout even while mWriting == true (when HTTP/2 flow control stalls
    // StartWrite). Returns true if slow-consumer abort was triggered on this call (setting
    // *doCancelCtx when an in-flight write has already stalled past the non-OK cancel grace so the
    // caller can invoke TryCancel() after releasing mSlot->mu, and pushing a kSessionCancelled
    // EventItem into *outEvents when provided).
    bool enforceSlowConsumerLocked(bool* doCancelCtx, std::vector<EventItem>* outEvents)
    {
        if (mFinished || !mSlot || mSlot->finishWithStatus)
        {
            return false;
        }
        // Once the engine enters sticky ENGINE_DEAD state, bypass slow-consumer backpressure so
        // synthesized ERROR(ENGINE_DEAD) terminal frames and the ENGINE_DEAD SessionNotice are
        // never dropped (session.proto:13-16, 192-194).
        if (mState->engineDead.load(std::memory_order_acquire))
        {
            return false;
        }
        // Never trip slow-consumer backpressure on the initial SessionAccepted handshake before
        // it has been written (e.g., when configured hardUnconsumedBytes is smaller than the
        // serialized SessionAccepted message).
        if (!mSlot->acceptedSent && mSlot->emittedFrameSeq == 0 && mSlot->outbox.size() == 1
            && !mSlot->outbox.front().isFrame)
        {
            return false;
        }
        std::string slowReason;
        if (!checkSlowConsumerLocked(*mSlot, &slowReason))
        {
            return false;
        }
        stashUnsentOutboxLocked(*mSlot);
        mSlot->closing = true;
        mSlot->finishWithStatus = true;
        mSlot->finishStatus = Status(StatusCode::UNAVAILABLE, slowReason);
        requestPendingFinishLocked(mSlot->finishStatus);
        maybeQueueCancelEventLocked(outEvents);
        if (mCtxAlive && mCtx != nullptr && isInflightWriteStalledLocked(steadyNowNs()))
        {
            *doCancelCtx = true;
        }
        return true;
    }

    // Must be called WITH mSlot->mu held. Allows an explicit non-OK status from finishSession()
    // to upgrade an already-latched OK or generic CANCELLED pending finish status before Finish(),
    // and requests TryCancel() only when an actual StartWrite() is already stalled past grace.
    void overridePendingFinishStatusLocked(Status const& status, bool* doCancelCtx = nullptr)
    {
        if (mFinished)
        {
            return;
        }
        if (mPendingFinish)
        {
            StatusCode const prev = mPendingFinishStatus.error_code();
            if (prev == StatusCode::OK
                || (prev == StatusCode::CANCELLED && status.error_code() != StatusCode::CANCELLED))
            {
                mPendingFinishStatus = status;
            }
        }
        else if (!status.ok())
        {
            requestPendingFinishLocked(status);
        }
        if (doCancelCtx != nullptr && !status.ok() && mCtxAlive && mCtx != nullptr
            && isInflightWriteStalledLocked(steadyNowNs()))
        {
            *doCancelCtx = true;
        }
    }

    // Deferred coalescing batch populated under mSlot->mu and processed outside all locks.
    struct CoalesceBatch
    {
        std::vector<OutboundSessionMsg> items;
        uint32_t maxRowsPerFrame = 1024;
        uint32_t maxFrameBytes = 16 * 1024 * 1024;
        uint64_t emittedFrameSeqSnapshot = 0;
        size_t reservedBytes = 0;
    };

    // Post-lock action plan produced under mSlot->mu and executed after releasing mSlot->mu.
    struct OutboundAction
    {
        bool doWrite = false;
        bool doFinish = false;
        bool doCancelCtx = false;
        Status finishStatus = Status::OK;
        std::vector<EventItem> pendingEvents;
        CoalesceBatch coalesceBatch;

        bool needsReactorCall() const noexcept
        {
            return doWrite || doFinish || doCancelCtx || !coalesceBatch.items.empty();
        }
    };

    // Execute an OutboundAction AFTER releasing mSlot->mu (and without holding mState->mutex).
    // Caller MUST already hold a reactor hold (via ReactorHoldGuard or addHold() acquired under
    // mSlot->mu when action.needsReactorCall() was true); never call this on an unheld reactor.
    void executeOutboundAction(OutboundAction&& action, bool releaseHold)
    {
        struct ReleaseHoldGuard
        {
            RefCountedReactor* reactor;

            ~ReleaseHoldGuard() noexcept
            {
                if (reactor != nullptr)
                {
                    reactor->removeHold();
                }
            }
        } holdGuard{releaseHold ? this : nullptr};

        emitSessionEvents(*mState, action.pendingEvents);
        bool const hasCoalesce = !action.coalesceBatch.items.empty();
        if (action.doCancelCtx)
        {
            tryCancelContext();
        }
        if (hasCoalesce)
        {
            runCoalescedWrite(std::move(action.coalesceBatch));
        }
        else if (action.doWrite)
        {
            StartWrite(&mWriteBuf);
        }
        else if (action.doFinish)
        {
            Finish(std::move(action.finishStatus));
        }
    }

    // Must be called WITH mSlot->mu held (and WITHOUT mState->mutex). Claims mWriting or mFinished
    // atomically inside the caller's critical section so OnCancel/OnWriteDone cannot Finish before
    // the caller executes executeOutboundAction() / startPreparedWrite() / finishNow() after
    // releasing mSlot->mu. If coalescing is needed, pops the frames to merge into *coalesceBatch
    // and marks mWriting = true so the caller can perform protobuf ParseFromString/coalesceFrameInto/
    // SerializeAsString OUTSIDE mSlot->mu, then call runCoalescedWrite().
    void prepareNextLocked(bool* doWrite, bool* doFinish, Status* finishSt, bool* doCancelCtx,
        std::vector<EventItem>* outEvents, CoalesceBatch* coalesceBatch)
    {
        *doWrite = false;
        *doFinish = false;
        if (mFinished)
        {
            return;
        }
        if (mWriting)
        {
            // Enforce hardUnconsumedBytes and stallTimeoutMs even while an HTTP/2 write is
            // stalled in flight; cancelling the context unwinds the blocked write.
            bool localCancel = false;
            if (enforceSlowConsumerLocked(&localCancel, outEvents))
            {
                if (doCancelCtx != nullptr && localCancel)
                {
                    *doCancelCtx = true;
                }
            }
            return;
        }
        if (mPendingFinish)
        {
            // If an OK finish or a drain-before-finish shutdown status was somehow latched while
            // outbound messages remain queued (e.g. unmerged tail frames pushed back from off-lock
            // coalescing), keep draining outbox before claiming Finish(). Immediate non-OK aborts
            // terminate right away.
            if ((mPendingFinishStatus.ok() || mSlot->drainOutboxBeforeFinish) && !mCancelled && !mSlot->outbox.empty())
            {
                mPendingFinish = false;
            }
            else
            {
                tryClaimDeferredFinishLocked(doFinish, finishSt);
                return;
            }
        }
        if (mCancelled)
        {
            requestPendingFinishLocked(
                mSlot->finishWithStatus ? mSlot->finishStatus : Status(StatusCode::CANCELLED, "session cancelled"));
            tryClaimDeferredFinishLocked(doFinish, finishSt);
            return;
        }

        // Check C++ slow-consumer hard backpressure before writing next frame.
        {
            bool localCancel = false;
            enforceSlowConsumerLocked(&localCancel, outEvents);
        }

        if (!mSlot->outbox.empty())
        {
            OutboundSessionMsg item = std::move(mSlot->outbox.front());
            mSlot->outbox.pop_front();
            mSlot->outboxBytes = (mSlot->outboxBytes > item.byteSize) ? (mSlot->outboxBytes - item.byteSize) : 0;

            // C++ backlog frame coalescing: if multiple Frame messages sit back-to-back ahead of
            // any barrier and backlog exceeds merge threshold, pop them for off-lock merging.
            constexpr size_t kProtoHardCap = static_cast<size_t>(std::numeric_limits<int>::max());
            size_t const sendCap = (mState->maxSendMsgBytes > 0) ? mState->maxSendMsgBytes : kProtoHardCap;
            size_t effectiveMaxFrameBytes = std::min(sendCap, kProtoHardCap);
            if (mSlot->maxFrameBytes > 0)
            {
                effectiveMaxFrameBytes = std::min(effectiveMaxFrameBytes, static_cast<size_t>(mSlot->maxFrameBytes));
            }
            uint64_t const unconsumedFrames = (mSlot->emittedFrameSeq > mSlot->consumedFrameSeq)
                ? (mSlot->emittedFrameSeq - mSlot->consumedFrameSeq)
                : 0;
            size_t const unconsumedBytes
                = mSlot->outboxBytes + mSlot->unackedBytes + mSlot->encodingBytes + item.byteSize;
            bool const shouldCoalesce = item.isFrame && !mSlot->outbox.empty() && mSlot->outbox.front().isFrame
                && (item.byteSize <= effectiveMaxFrameBytes
                    && mSlot->outbox.front().byteSize <= effectiveMaxFrameBytes - item.byteSize)
                && ((mSlot->mergeUnconsumedFrames > 0 && unconsumedFrames > mSlot->mergeUnconsumedFrames)
                    || (mSlot->mergeUnconsumedBytes > 0 && unconsumedBytes >= mSlot->mergeUnconsumedBytes));

            if (shouldCoalesce && coalesceBatch != nullptr)
            {
                // Pop consecutive Frame messages up to effectiveMaxFrameBytes (conservative pre-bound) and
                // release mSlot->mu before running protobuf ParseFromString / coalesceFrameInto /
                // SerializeToString so concurrent session progress/enqueue stays responsive.
                coalesceBatch->maxRowsPerFrame = mSlot->maxRowsPerFrame;
                coalesceBatch->maxFrameBytes = static_cast<uint32_t>(effectiveMaxFrameBytes);
                coalesceBatch->emittedFrameSeqSnapshot = mSlot->emittedFrameSeq;
                size_t accumBytes = item.byteSize;
                coalesceBatch->items.push_back(std::move(item));
                while (!mSlot->outbox.empty() && mSlot->outbox.front().isFrame)
                {
                    if ((mSlot->outbox.front().byteSize > effectiveMaxFrameBytes
                            || accumBytes > effectiveMaxFrameBytes - mSlot->outbox.front().byteSize)
                        && coalesceBatch->items.size() >= 2)
                    {
                        break;
                    }
                    size_t const nextSz = mSlot->outbox.front().byteSize;
                    accumBytes += nextSz;
                    coalesceBatch->items.push_back(std::move(mSlot->outbox.front()));
                    mSlot->outbox.pop_front();
                    mSlot->outboxBytes = (mSlot->outboxBytes > nextSz) ? (mSlot->outboxBytes - nextSz) : 0;
                }
                coalesceBatch->reservedBytes = accumBytes;
                mSlot->encodingBytes += accumBytes;
                mWriteStartNs = 0;
                mWriting = true;
                return;
            }
            if (item.isFrame)
            {
                // Single-frame hot path: read frame_seq via zero-allocation wire peek (or pre-parsed
                // item.frameSeq) so mSlot->mu is never held across full protobuf deserialization.
                // Only fall back to full parse/re-serialize when frame_seq is 0 (needs assignment).
                uint64_t origSeq = item.frameSeq;
                bool peeked = (origSeq > 0);
                if (!peeked)
                {
                    peeked = peekFrameSeqWire(item.serialized, &origSeq);
                }
                if (peeked && origSeq > 0)
                {
                    mSlot->emittedFrameSeq = std::max(mSlot->emittedFrameSeq, origSeq);
                    item.frameSeq = origSeq;
                }
                else
                {
                    pb::ServerMessage msg;
                    if (msg.ParseFromString(item.serialized) && msg.has_frame())
                    {
                        uint64_t const parsedSeq = msg.frame().frame_seq();
                        uint64_t const seq = (parsedSeq > 0) ? parsedSeq : (mSlot->emittedFrameSeq + 1);
                        mSlot->emittedFrameSeq = std::max(mSlot->emittedFrameSeq, seq);
                        if (parsedSeq != seq)
                        {
                            msg.mutable_frame()->set_frame_seq(seq);
                            item.serialized = msg.SerializeAsString();
                            item.byteSize = item.serialized.size();
                        }
                        item.frameSeq = seq;
                    }
                }
            }

            stageOutboundWriteLocked(std::move(item), /*fromCoalesced=*/false);
            mWriting = true;
            *doWrite = true;
            return;
        }

        if (mSlot->finishWithStatus)
        {
            requestPendingFinishLocked(mSlot->finishStatus);
            tryClaimDeferredFinishLocked(doFinish, finishSt);
            return;
        }
    }

    void prepareNextLocked(OutboundAction* action)
    {
        prepareNextLocked(&action->doWrite, &action->doFinish, &action->finishStatus, &action->doCancelCtx,
            &action->pendingEvents, &action->coalesceBatch);
    }

    void startPreparedWrite()
    {
        StartWrite(&mWriteBuf);
    }

    // Executes deferred frame coalescing OUTSIDE mSlot->mu and mState->mutex, commits the resulting
    // frame to slot accounting under mSlot->mu, and kicks off StartWrite(&mWriteBuf).
    // Caller must hold a ReactorHoldGuard / addHold() until this returns.
    void runCoalescedWrite(CoalesceBatch&& batch)
    {
        if (batch.items.empty())
        {
            if (batch.reservedBytes > 0)
            {
                std::lock_guard slotLock(mSlot->mu);
                mSlot->encodingBytes
                    = (mSlot->encodingBytes > batch.reservedBytes) ? (mSlot->encodingBytes - batch.reservedBytes) : 0;
            }
            return;
        }
        size_t const reservedBytes = batch.reservedBytes;

        struct EncodingBytesGuard
        {
            std::shared_ptr<SessionSlot> slot;
            size_t bytes = 0;
            bool committed = false;

            ~EncodingBytesGuard() noexcept
            {
                if (!committed && bytes > 0 && slot)
                {
                    try
                    {
                        std::lock_guard slotLock(slot->mu);
                        slot->encodingBytes = (slot->encodingBytes > bytes) ? (slot->encodingBytes - bytes) : 0;
                    }
                    catch (...)
                    {
                    }
                }
            }
        } encodingGuard{mSlot, reservedBytes, false};

        OutboundSessionMsg item = std::move(batch.items.front());
        std::vector<OutboundSessionMsg> unmerged;
        uint64_t mergedCount = 0;

        pb::ServerMessage baseMsg;
        if (baseMsg.ParseFromString(item.serialized) && baseMsg.has_frame())
        {
            // Intentionally keep maxSeq (not contiguous renumbering): Python's _SessionState tracks
            // unacked_frames using its assigned frame_seq, so preserving maxSeq ensures client
            // consumed_frame_seq drains every absorbed frame cleanly in both C++ and Python.
            uint64_t const origBaseSeq = baseMsg.frame().frame_seq();
            uint64_t maxSeq = origBaseSeq;
            size_t idx = 1;
            for (; idx < batch.items.size(); ++idx)
            {
                pb::ServerMessage nextMsg;
                if (!nextMsg.ParseFromString(batch.items[idx].serialized) || !nextMsg.has_frame())
                {
                    break;
                }
                if (!coalesceFrameInto(
                        *baseMsg.mutable_frame(), nextMsg.frame(), batch.maxRowsPerFrame, batch.maxFrameBytes))
                {
                    break;
                }
                maxSeq = std::max(maxSeq, nextMsg.frame().frame_seq());
                ++mergedCount;
            }
            uint64_t seq = (maxSeq > 0) ? maxSeq : (batch.emittedFrameSeqSnapshot + 1);
            bool serializeOk = true;
            if (mergedCount > 0)
            {
                baseMsg.mutable_frame()->set_frame_seq(seq);
                std::string serialized;
                if (baseMsg.SerializeToString(&serialized)
                    && (batch.maxFrameBytes == 0 || serialized.size() <= static_cast<size_t>(batch.maxFrameBytes)))
                {
                    mState->coalescedFrameCount.fetch_add(mergedCount, std::memory_order_relaxed);
                    item.serialized = std::move(serialized);
                    item.byteSize = item.serialized.size();
                    item.frameSeq = seq;
                }
                else
                {
                    // Serialization failed or exceeded the wire cap: abort the merge and push all
                    // absorbed frames back into unmerged so no frame is dropped or sent empty.
                    serializeOk = false;
                    mergedCount = 0;
                    idx = 1;
                }
            }
            else if (origBaseSeq != seq)
            {
                baseMsg.mutable_frame()->set_frame_seq(seq);
                std::string serialized;
                if (baseMsg.SerializeToString(&serialized))
                {
                    item.serialized = std::move(serialized);
                    item.byteSize = item.serialized.size();
                    item.frameSeq = seq;
                }
                else
                {
                    serializeOk = false;
                }
            }
            else
            {
                item.frameSeq = seq;
            }
            if (!serializeOk && item.frameSeq == 0)
            {
                item.frameSeq = (origBaseSeq > 0) ? origBaseSeq : (batch.emittedFrameSeqSnapshot + 1);
            }
            for (; idx < batch.items.size(); ++idx)
            {
                unmerged.push_back(std::move(batch.items[idx]));
            }
        }
        else
        {
            for (size_t idx = 1; idx < batch.items.size(); ++idx)
            {
                unmerged.push_back(std::move(batch.items[idx]));
            }
        }

        bool doWrite = false;
        bool doFinish = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard slotLock(mSlot->mu);
            if (reservedBytes > 0)
            {
                mSlot->encodingBytes
                    = (mSlot->encodingBytes > reservedBytes) ? (mSlot->encodingBytes - reservedBytes) : 0;
            }
            encodingGuard.committed = true;
            // Put any unmerged frames back at the front of the outbox in original order.
            if (!unmerged.empty())
            {
                for (auto it = unmerged.rbegin(); it != unmerged.rend(); ++it)
                {
                    mSlot->outboxBytes += it->byteSize;
                    mSlot->outbox.push_front(std::move(*it));
                }
            }
            if (mFinished || mCancelled
                || (mSlot->finishWithStatus && !mSlot->finishStatus.ok() && !mSlot->drainOutboxBeforeFinish))
            {
                mWriting = false;
                mWriteStartNs = 0;
                if (item.isFrame && !item.serialized.empty())
                {
                    mSlot->unsentMessages.push_back(std::move(item.serialized));
                }
                stashUnsentOutboxLocked(*mSlot);
                if (!mPendingFinish && !mFinished)
                {
                    requestPendingFinishLocked(mSlot->finishWithStatus
                            ? mSlot->finishStatus
                            : Status(StatusCode::CANCELLED, "session cancelled"));
                }
                tryClaimDeferredFinishLocked(&doFinish, &finishSt);
            }
            else
            {
                stageOutboundWriteLocked(std::move(item), /*fromCoalesced=*/true);
                doWrite = true;
            }
        }
        if (doWrite)
        {
            StartWrite(&mWriteBuf);
        }
        else if (doFinish)
        {
            Finish(finishSt);
        }
    }

    void finishNow(Status status)
    {
        Finish(std::move(status));
    }

    void OnWriteDone(bool ok) override
    {
        ReactorHoldGuard guard(this);
        OutboundAction action;
        {
            std::lock_guard slotLock(mSlot->mu);
            mWriting = false;
            mWriteStartNs = 0;
            if (!ok)
            {
                if (mInflightWriteIsFrame && !mInflightWriteSerialized.empty())
                {
                    mSlot->unsentMessages.push_back(std::move(mInflightWriteSerialized));
                }
                mInflightWriteSerialized.clear();
                mInflightWriteIsFrame = false;
                mSlot->closing = true;
                if (!mSlot->finishWithStatus || mSlot->finishStatus.error_code() == StatusCode::OK)
                {
                    mSlot->finishWithStatus = true;
                    mSlot->finishStatus = Status(StatusCode::CANCELLED, "write failed");
                }
                stashUnsentOutboxLocked(*mSlot);
                mCancelled = true;
                maybeQueueCancelEventLocked(&action.pendingEvents);
                requestPendingFinishLocked(
                    mSlot->finishWithStatus ? mSlot->finishStatus : Status(StatusCode::CANCELLED, "write failed"));
                tryClaimDeferredFinishLocked(&action.doFinish, &action.finishStatus);
            }
            else if (mLastWriteWasEngineDead)
            {
                mInflightWriteSerialized.clear();
                mInflightWriteIsFrame = false;
                mSlot->closing = true;
                requestPendingFinishLocked(Status::OK);
                tryClaimDeferredFinishLocked(&action.doFinish, &action.finishStatus);
            }
            else
            {
                mInflightWriteSerialized.clear();
                mInflightWriteIsFrame = false;
                prepareNextLocked(&action);
            }
        }
        executeOutboundAction(std::move(action), /*releaseHold=*/false);
    }

    void OnCancel() override
    {
        ReactorHoldGuard guard(this);
        bool doFinish = false;
        std::vector<EventItem> pendingEvents;
        Status finishSt(StatusCode::CANCELLED, "session cancelled");
        {
            std::lock_guard slotLock(mSlot->mu);
            mCancelled = true;
            mSlot->closing = true;
            if (!mSlot->finishWithStatus || mSlot->finishStatus.error_code() == StatusCode::OK)
            {
                mSlot->finishWithStatus = true;
                mSlot->finishStatus = finishSt;
            }
            stashUnsentOutboxLocked(*mSlot);
            maybeQueueCancelEventLocked(&pendingEvents);
            if (!mReading && !mFinished)
            {
                requestPendingFinishLocked(mSlot->finishWithStatus ? mSlot->finishStatus : finishSt);
                tryClaimDeferredFinishLocked(&doFinish, &finishSt);
            }
        }
        emitSessionEvents(*mState, pendingEvents);
        if (doFinish)
        {
            Finish(finishSt);
        }
    }

    void OnDone() override
    {
        // Step 1: Detach reactor and collect unsent/cancelled events under mSlot->mu ONLY
        // (never hold mSlot->mu while acquiring mState->mutex).
        std::vector<EventItem> pendingEvents;
        {
            std::lock_guard slotLock(mSlot->mu);
            mCtxAlive = false;
            mCtx = nullptr;
            mReadPaused = false;
            mSlot->reactor = nullptr;
            mSlot->detached = true;
            if (mInflightWriteIsFrame && !mInflightWriteSerialized.empty())
            {
                mSlot->unsentMessages.push_back(std::move(mInflightWriteSerialized));
                mInflightWriteSerialized.clear();
                mInflightWriteIsFrame = false;
            }
            collectSessionUnsentEventsLocked(*mSlot, pendingEvents);
            maybeQueueCancelEventLocked(&pendingEvents);
        }

        // Step 2: Erase from server registries and publish collected events under mState->mutex.
        // Always check pausedSessionReaders defensively so no queued hold can ever leak if
        // OnDone() races with pause registration.
        bool notifySession = false;
        size_t pausedRemoved = 0;
        {
            std::lock_guard stateLock(mState->mutex);
            if (!mState->pausedSessionReaders.empty())
            {
                auto& vec = mState->pausedSessionReaders;
                auto const oldSize = vec.size();
                vec.erase(std::remove(vec.begin(), vec.end(), this), vec.end());
                pausedRemoved = oldSize - vec.size();
            }
            for (auto& ev : pendingEvents)
            {
                pushSessionEventLocked(*mState, std::move(ev));
                notifySession = true;
            }
            mState->sessions.erase(mStreamId);
        }
        if (notifySession)
        {
            mState->eventCv.notify_one();
        }
        for (size_t i = 0; i < pausedRemoved; ++i)
        {
            removeHold();
        }
        removeHold();
    }

    static void advanceProgressLocked(SessionSlot& slot, uint64_t consumedSeq)
    {
        if (consumedSeq <= slot.consumedFrameSeq)
        {
            return;
        }
        slot.consumedFrameSeq = std::min(consumedSeq, slot.emittedFrameSeq);
        while (!slot.unackedFrames.empty() && slot.unackedFrames.front().first <= slot.consumedFrameSeq)
        {
            size_t sz = slot.unackedFrames.front().second;
            slot.unackedFrames.pop_front();
            slot.unackedBytes = (slot.unackedBytes > sz) ? (slot.unackedBytes - sz) : 0;
        }
        slot.stallSinceNs = 0;
        updateStallTimerLocked(slot, steadyNowNs());
    }

    static void updateStallTimerLocked(SessionSlot& slot, uint64_t currentNs)
    {
        size_t const unconsumedBytes = slot.outboxBytes + slot.unackedBytes + slot.encodingBytes;
        bool const shouldTick = (slot.emittedFrameSeq > slot.consumedFrameSeq)
            && (!slot.outbox.empty() || slot.encodingBytes > 0
                || (slot.mergeUnconsumedBytes > 0 && unconsumedBytes > slot.mergeUnconsumedBytes));
        if (shouldTick)
        {
            if (slot.stallSinceNs == 0)
            {
                slot.stallSinceNs = currentNs;
            }
        }
        else
        {
            slot.stallSinceNs = 0;
        }
    }

    static bool checkSlowConsumerLocked(SessionSlot& slot, std::string* reason)
    {
        size_t const unconsumedBytes = slot.outboxBytes + slot.unackedBytes + slot.encodingBytes;
        if (slot.hardUnconsumedBytes > 0 && unconsumedBytes > slot.hardUnconsumedBytes)
        {
            *reason = "slow consumer hard threshold exceeded: unconsumed_bytes=" + std::to_string(unconsumedBytes)
                + " > " + std::to_string(slot.hardUnconsumedBytes);
            return true;
        }
        uint64_t currentNs = steadyNowNs();
        updateStallTimerLocked(slot, currentNs);
        if (slot.stallTimeoutMs > 0 && slot.stallSinceNs > 0)
        {
            uint64_t elapsedMs = (currentNs - slot.stallSinceNs) / 1000000ULL;
            if (elapsedMs >= slot.stallTimeoutMs)
            {
                *reason = "slow consumer stall timeout exceeded: " + std::to_string(elapsedMs)
                    + "ms >= " + std::to_string(slot.stallTimeoutMs) + "ms";
                return true;
            }
        }
        return false;
    }

private:
    // Must be called WITH mSlot->mu held. Emits at most one kSessionCancelled event per session.
    void maybeQueueCancelEventLocked(std::vector<EventItem>* outEvents)
    {
        if (!mCancelEventEmitted)
        {
            mCancelEventEmitted = true;
            if (outEvents != nullptr)
            {
                EventItem ev;
                ev.kind = EventKind::kSessionCancelled;
                ev.id = mStreamId;
                outEvents->push_back(std::move(ev));
            }
        }
    }

    // Must be called WITH mSlot->mu held. Updates per-session frame accounting and stages mWriteBuf
    // and inflight write state immediately before releasing mSlot->mu and invoking StartWrite().
    void stageOutboundWriteLocked(OutboundSessionMsg&& item, bool fromCoalesced)
    {
        if (item.isFrame && item.frameSeq > 0)
        {
            if (fromCoalesced)
            {
                mSlot->emittedFrameSeq = std::max(mSlot->emittedFrameSeq, item.frameSeq);
            }
            mSlot->unackedFrames.emplace_back(item.frameSeq, item.byteSize);
            mSlot->unackedBytes += item.byteSize;
        }
        else if (!fromCoalesced && !item.isFrame)
        {
            mSlot->acceptedSent = true;
        }
        if (fromCoalesced || (item.isFrame && item.frameSeq > 0))
        {
            updateStallTimerLocked(*mSlot, steadyNowNs());
        }
        mLastWriteWasEngineDead = item.isEngineDead;
        mInflightWriteIsFrame = item.isFrame;
        mWriteBuf = toBuffer(item.serialized);
        if (item.isFrame)
        {
            mInflightWriteSerialized = std::move(item.serialized);
        }
        else
        {
            mInflightWriteSerialized.clear();
        }
        mWriteStartNs = steadyNowNs();
    }

    // Must be called WITH mSlot->mu held. True when outbound messages are still queued, being
    // coalesced off-lock, or in flight in StartWrite().
    bool hasPendingOutboundLocked() const noexcept
    {
        return !mSlot->outbox.empty() || mSlot->encodingBytes > 0 || mWriting;
    }

    // Must be called WITH mSlot->mu held from OnReadDone() whenever the read loop stops (EOF,
    // cancel, server stop, or slot closing). Latches a pending Finish without aborting graceful
    // drain of queued notices / tail frames or off-lock coalescing batches.
    void maybeLatchFinishOnReadLocked()
    {
        if (mCancelled)
        {
            requestPendingFinishLocked(
                mSlot->finishWithStatus ? mSlot->finishStatus : Status(StatusCode::CANCELLED, "session cancelled"));
            return;
        }
        if (mSlot->finishWithStatus)
        {
            if ((!mSlot->finishStatus.ok() && !mSlot->drainOutboxBeforeFinish) || !hasPendingOutboundLocked())
            {
                requestPendingFinishLocked(mSlot->finishStatus);
            }
            return;
        }
        if (mState->stopped.load(std::memory_order_acquire) && !hasPendingOutboundLocked())
        {
            mSlot->closing = true;
            mSlot->finishWithStatus = true;
            mSlot->finishStatus = Status(StatusCode::UNAVAILABLE, "server stopped");
            mSlot->drainOutboxBeforeFinish = false;
            requestPendingFinishLocked(mSlot->finishStatus);
        }
    }

    void requestPendingFinishLocked(Status status)
    {
        if (mFinished)
        {
            return;
        }
        if (!mPendingFinish)
        {
            mPendingFinish = true;
            mPendingFinishStatus = std::move(status);
        }
    }

    void tryClaimDeferredFinishLocked(bool* doFinish, Status* finishSt)
    {
        if (!mFinished && mPendingFinish && !mWriting && mReadLaunchDepth == 0 && mCancellingCount == 0)
        {
            mFinished = true;
            mPendingFinish = false;
            *doFinish = true;
            *finishSt = mPendingFinishStatus;
        }
    }

    void completeReadLaunch()
    {
        bool doFinish = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard slotLock(mSlot->mu);
            if (mReadLaunchDepth > 0)
            {
                --mReadLaunchDepth;
            }
            // If mPendingFinish is set (from OnWriteDone / prepareNextLocked / finishSession /
            // stop, or OnCancel once mReading has cleared), claim Finish immediately now that
            // StartRead has returned into gRPC.
            tryClaimDeferredFinishLocked(&doFinish, &finishSt);
        }
        if (doFinish)
        {
            Finish(finishSt);
        }
    }

    std::shared_ptr<SharedState> mState;
    std::shared_ptr<SessionSlot> mSlot;
    grpc::CallbackServerContext* mCtx = nullptr;
    bool mCtxAlive = true;
    uint64_t mStreamId = 0;
    ByteBuffer mReadBuf;
    ByteBuffer mWriteBuf;
    std::string mInflightWriteSerialized;
    bool mInflightWriteIsFrame = false;
    uint32_t mReadLaunchDepth = 0;
    uint32_t mCancellingCount = 0;
    bool mReading = true;
    bool mReadPaused = false;
    bool mWriting = false;
    uint64_t mWriteStartNs = 0;
    bool mFinished = false;
    bool mPendingFinish = false;
    Status mPendingFinishStatus = Status::OK;
    bool mCancelled = false;
    bool mCancelEventEmitted = false;
    bool mReadEof = false;
    bool mLastWriteWasEngineDead = false;
};

// ---------------------------------------------------------------------------
// Generic Unary Call Reactor (ControlService unary RPCs + ReleaseBlobs)
// Also handles ControlService.Health(run_probe=false) directly in C++ (zero GIL).
// ---------------------------------------------------------------------------

class UnaryCallReactor final : public RefCountedReactor
{
public:
    UnaryCallReactor(std::shared_ptr<SharedState> state, std::string method, grpc::CallbackServerContext* ctx,
        bool fastControlHealth = false)
        : mState(std::move(state))
        , mMethod(std::move(method))
        , mMetadata(extractMetadata(ctx))
        , mFastControlHealth(fastControlHealth)
    {
        ReactorHoldGuard guard(this);
        StartRead(&mReqBuf);
    }

    void OnReadDone(bool ok) override
    {
        ReactorHoldGuard guard(this);
        if (!ok)
        {
            bool finishNow = false;
            {
                std::lock_guard lock(mState->mutex);
                mReading = false;
                if (!mFinished)
                {
                    mFinished = true;
                    finishNow = true;
                }
            }
            if (finishNow)
            {
                Finish(Status(StatusCode::CANCELLED, "call read failed"));
            }
            return;
        }
        // Fast path: ControlService.Health(probe=false) answered directly in C++ without acquiring the Python GIL.
        if (mFastControlHealth)
        {
            pb::HealthRequest hreq;
            if (parseFromBuffer(mReqBuf, &hreq) && !hreq.probe())
            {
                pb::HealthResponse hresp;
                bool cancelled = false;
                {
                    std::lock_guard lock(mState->mutex);
                    mReading = false;
                    if (mFinished)
                    {
                        return;
                    }
                    mFinished = true;
                    if (mCancelled)
                    {
                        cancelled = true;
                    }
                    else
                    {
                        int const st = mState->healthState;
                        bool const alive = (st != static_cast<int>(pb::HEALTH_STATE_DEAD));
                        // Align with Python control_servicer.py: during graceful DRAINING
                        // (HEALTH_STATE_NOT_SERVING while executor is alive and healthy),
                        // executor_loop and transceiver remain ok=true; they are only unhealthy
                        // when engine is DEAD or explicitly reported unhealthy. Keep
                        // HEALTH_STATE_STARTING uncoerced until Python publishes SERVING.
                        bool const executorOk = alive && mState->healthExecutorOk;
                        hresp.set_state(static_cast<pb::HealthState>(st));
                        hresp.set_active_handoffs(mState->activeHandoffs);
                        auto* c1 = hresp.add_checks();
                        c1->set_name("executor_loop");
                        c1->set_ok(executorOk);
                        c1->set_message(executorOk
                                ? "ok"
                                : (mState->healthMessage.empty() ? "executor unhealthy" : mState->healthMessage));
                        auto* c2 = hresp.add_checks();
                        c2->set_name("adapter");
                        c2->set_ok(alive);
                        c2->set_message(alive ? "ok" : "engine dead");
                        if (!mState->healthTransferBackend.empty())
                        {
                            auto* c3 = hresp.add_checks();
                            c3->set_name("transceiver");
                            c3->set_ok(executorOk);
                            c3->set_message(mState->healthTransferBackend);
                        }
                    }
                }
                if (cancelled)
                {
                    Finish(Status(StatusCode::CANCELLED, "call cancelled"));
                    return;
                }
                mRespBuf = serializeToBuffer(hresp);
                StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
                return;
            }
        }

        std::string reqData = toString(mReqBuf);

        bool finishNow = false;
        bool enqueued = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mReading = false;
            enqueued = tryEnqueueControlCallOpenLocked(*mState, this, mState->unaryCalls, EventKind::kUnaryCall,
                mMethod, std::move(reqData), mMetadata, mCancelled, "call cancelled", &mFinished, &mRegistered,
                &mCallId, &finishNow, &finishSt);
        }
        if (finishNow)
        {
            Finish(finishSt);
            return;
        }
        if (enqueued)
        {
            mState->controlCv.notify_one();
        }
    }

    // Must be called WITH mState->mutex held. Marks reactor finished before unlocking and adds a hold
    // that the caller MUST pair with removeHold() after reply()/fail() returns.
    bool claimFinishLocked()
    {
        if (mFinished)
        {
            return false;
        }
        mFinished = true;
        addHold();
        return true;
    }

    void reply(std::string_view data)
    {
        mRespBuf = toBuffer(data);
        StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
    }

    void fail(Status status)
    {
        Finish(std::move(status));
    }

    void OnCancel() override
    {
        ReactorHoldGuard guard(this);
        bool finishNow = false;
        bool notifyControl = false;
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            bool const removed = mRegistered && (mState->unaryCalls.erase(mCallId) > 0);
            if (removed)
            {
                EventItem ev;
                ev.kind = EventKind::kCallCancelled;
                ev.id = mCallId;
                ev.method = mMethod;
                pushControlEventLocked(*mState, std::move(ev));
                notifyControl = true;
            }
            if (!mReading && !mFinished && removed)
            {
                mFinished = true;
                finishNow = true;
            }
        }
        if (notifyControl)
        {
            mState->controlCv.notify_one();
        }
        if (finishNow)
        {
            Finish(Status(StatusCode::CANCELLED, "call cancelled"));
        }
    }

    void OnDone() override
    {
        {
            std::lock_guard lock(mState->mutex);
            if (mRegistered)
            {
                mState->unaryCalls.erase(mCallId);
            }
        }
        removeHold();
    }

private:
    std::shared_ptr<SharedState> mState;
    std::string mMethod;
    std::vector<std::pair<std::string, std::string>> mMetadata;
    bool mFastControlHealth = false;
    uint64_t mCallId = 0;
    bool mReading = true;
    bool mRegistered = false;
    bool mCancelled = false;
    bool mFinished = false;
    ByteBuffer mReqBuf;
    ByteBuffer mRespBuf;
};

// ---------------------------------------------------------------------------
// Generic Server-Streaming Reactor (SubscribeKvEvents, FetchBlob)
// ---------------------------------------------------------------------------

class ServerStreamReactor final : public RefCountedReactor
{
public:
    ServerStreamReactor(std::shared_ptr<SharedState> state, std::string method, grpc::CallbackServerContext* ctx)
        : mState(std::move(state))
        , mMethod(std::move(method))
        , mMetadata(extractMetadata(ctx))
        , mCtx(ctx)
    {
        ReactorHoldGuard guard(this);
        StartRead(&mReqBuf);
    }

    // Safely cancel the gRPC ServerContext to unwind a flow-control-stalled StartWrite()
    // (must only be called while holding a ReactorHoldGuard / mHolds).
    // Holds mCancellingCount > 0 across cancellation so deferred Finish() cannot run
    // (and gRPC cannot invoke OnDone() and destroy the CallbackServerContext) while
    // cancellation is still in flight.
    // When finishing non-OK, preserves the latched finish status via grpc_call_cancel_with_status().
    void tryCancelContext()
    {
        grpc::CallbackServerContext* ctx = nullptr;
        Status cancelStatus = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            if (!mFinished && mCtxAlive && mCtx != nullptr)
            {
                ctx = mCtx;
                if (mFinishPending)
                {
                    cancelStatus = mFinishStatus;
                }
                ++mCancellingCount;
            }
        }
        if (ctx == nullptr)
        {
            return;
        }

        struct CancelGuard
        {
            ServerStreamReactor* self;

            ~CancelGuard() noexcept
            {
                bool doFinish = false;
                Status finishSt = Status::OK;
                try
                {
                    {
                        std::lock_guard lock(self->mState->mutex);
                        if (self->mCancellingCount > 0)
                        {
                            --self->mCancellingCount;
                        }
                        self->tryClaimDeferredFinishLocked(&doFinish, &finishSt);
                    }
                    if (doFinish)
                    {
                        self->Finish(finishSt);
                    }
                }
                catch (...)
                {
                    // Guard destructor must not throw while unwinding; swallow unexpected lock errors.
                }
            }
        } cancelGuard{this};

        cancelServerContextWithStatus(ctx, cancelStatus);
    }

    void OnReadDone(bool ok) override
    {
        ReactorHoldGuard guard(this);
        if (!ok)
        {
            bool finishNow = false;
            Status finishSt(StatusCode::CANCELLED, "stream read failed");
            {
                std::lock_guard lock(mState->mutex);
                mReading = false;
                if (!mFinished)
                {
                    if (mCancellingCount == 0)
                    {
                        mFinished = true;
                        finishNow = true;
                    }
                    else
                    {
                        mFinishPending = true;
                        mFinishStatus = finishSt;
                    }
                }
            }
            if (finishNow)
            {
                Finish(finishSt);
            }
            return;
        }
        std::string reqData = toString(mReqBuf);
        bool finishNow = false;
        bool enqueued = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mReading = false;
            enqueued = tryEnqueueControlCallOpenLocked(*mState, this, mState->serverStreams,
                EventKind::kServerStreamOpen, mMethod, std::move(reqData), mMetadata, mCancelled, "stream cancelled",
                &mFinished, &mRegistered, &mCallId, &finishNow, &finishSt);
        }
        if (finishNow)
        {
            Finish(finishSt);
            return;
        }
        if (enqueued)
        {
            mState->controlCv.notify_one();
        }
    }

    bool isAcceptingWritesLocked() const noexcept
    {
        return !mFinished && !mCancelled && !mFinishPending;
    }

    size_t pendingWriteBytesLocked() const noexcept
    {
        return mOutboxBytes + mInflightWriteBytes;
    }

    bool canAcceptWriteLocked(size_t maxOutboxBytes) const noexcept
    {
        if (!isAcceptingWritesLocked())
        {
            return true;
        }
        // Always allow a write when nothing is in flight or queued so single large chunks make progress.
        return (!mWriting && mOutbox.empty()) || pendingWriteBytesLocked() < maxOutboxBytes;
    }

    // Must be called WITH mState->mutex held. Records that the Python writer observed FULL (2)
    // and expects a single EVT_SERVER_STREAM_WRITABLE notification once outbox drops below the
    // low-water mark or the stream terminates.
    void markWriterWaitingLocked() noexcept
    {
        mWriterWaiting = true;
    }

    // Must be called WITH mState->mutex held. If a writer is waiting and either force==true
    // (terminal / cancel / stop path) or pending bytes dropped below the low-water mark (idle
    // included), clears mWriterWaiting and pushes one EVT_SERVER_STREAM_WRITABLE control event.
    // Returns true if an event was pushed so the caller should notify mState->controlCv outside lock.
    bool maybeEmitWritableLocked(bool force)
    {
        if (!mWriterWaiting)
        {
            return false;
        }
        if (!force)
        {
            bool const idle = (!mWriting && mOutbox.empty());
            size_t const lowWaterBytes = mState->serverStreamMaxOutboxBytes / 2;
            if (!idle && pendingWriteBytesLocked() >= lowWaterBytes)
            {
                return false;
            }
        }
        mWriterWaiting = false;
        if (mRegistered)
        {
            EventItem ev;
            ev.kind = EventKind::kServerStreamWritable;
            ev.id = mCallId;
            ev.method = mMethod;
            pushControlEventLocked(*mState, std::move(ev));
            return true;
        }
        return false;
    }

    bool enqueueWriteLocked(std::string data, bool* shouldWrite)
    {
        *shouldWrite = false;
        if (mFinished || mCancelled || mFinishPending)
        {
            return false;
        }
        mWriterWaiting = false;
        size_t const dataBytes = data.size();
        if (!mWriting && mOutbox.empty())
        {
            mWriteBuf = toBuffer(data);
            mInflightWriteBytes = dataBytes;
            mWriteStartNs = steadyNowNs();
            mWriting = true;
            addHold();
            *shouldWrite = true;
            return true;
        }
        mOutboxBytes += dataBytes;
        mOutbox.push_back(std::move(data));
        return true;
    }

    void requestFinishLocked(Status status, bool* shouldFinish, bool* shouldCancelCtx = nullptr,
        bool forceImmediateCancel = false, bool* notifyControl = nullptr)
    {
        *shouldFinish = false;
        if (shouldCancelCtx != nullptr)
        {
            *shouldCancelCtx = false;
        }
        if (maybeEmitWritableLocked(/*force=*/true) && notifyControl != nullptr)
        {
            *notifyControl = true;
        }
        if (mFinished)
        {
            return;
        }
        bool const hasPriorNonOk = mFinishPending && !mFinishStatus.ok();
        if (!hasPriorNonOk || !status.ok())
        {
            mFinishStatus = std::move(status);
        }
        mFinishPending = true;
        if (!mFinishStatus.ok())
        {
            // Non-OK aborts/shutdown must not drain stale queued chunks before delivering error.
            mOutbox.clear();
            mOutboxBytes = 0;
            if (mNonOkPendingSinceNs == 0)
            {
                mNonOkPendingSinceNs = steadyNowNs();
            }
        }
        if (!mReading && !mWriting)
        {
            if (mCancellingCount == 0)
            {
                mFinished = true;
                addHold();
                *shouldFinish = true;
            }
        }
        else if (!mFinishStatus.ok() && shouldCancelCtx != nullptr && !mCancelRequested && mCtxAlive && mCtx != nullptr)
        {
            // Only cancel the gRPC context immediately on explicit shutdown/force-cancel or if an
            // in-flight write has already stalled past kMaxNonOkWriteCancelGraceMs; otherwise let
            // OnWriteDone() commit Finish(mFinishStatus) so the application status code/message
            // is preserved instead of being overwritten with GRPC_STATUS_CANCELLED.
            uint64_t const curNs = steadyNowNs();
            bool const writeStalled = mWriting && mWriteStartNs > 0 && curNs > mWriteStartNs
                && (curNs - mWriteStartNs) >= kMaxNonOkWriteCancelGraceMs * 1000000ULL;
            if (forceImmediateCancel || writeStalled)
            {
                mCancelRequested = true;
                addHold();
                *shouldCancelCtx = true;
            }
        }
    }

    bool checkPendingNonOkStalledLocked(bool* shouldCancelCtx)
    {
        *shouldCancelCtx = false;
        if (mFinished || !mFinishPending || mFinishStatus.ok() || mCancelRequested || !mCtxAlive || mCtx == nullptr)
        {
            return false;
        }
        if (!mWriting && !mReading)
        {
            return false;
        }
        uint64_t const curNs = steadyNowNs();
        uint64_t const refNs = (mNonOkPendingSinceNs > 0) ? mNonOkPendingSinceNs : mWriteStartNs;
        if (refNs > 0 && curNs > refNs && (curNs - refNs) >= kMaxNonOkWriteCancelGraceMs * 1000000ULL)
        {
            mCancelRequested = true;
            addHold();
            *shouldCancelCtx = true;
            return true;
        }
        return false;
    }

    void startPreparedWrite()
    {
        StartWrite(&mWriteBuf);
    }

    void finishNow(Status status)
    {
        Finish(std::move(status));
    }

    void OnWriteDone(bool ok) override
    {
        ReactorHoldGuard guard(this);
        bool writeAgain = false;
        bool doFinish = false;
        bool notifyControl = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mWriting = false;
            mWriteStartNs = 0;
            mInflightWriteBytes = 0;
            if (!ok || mCancelled)
            {
                mOutbox.clear();
                mOutboxBytes = 0;
                notifyControl = maybeEmitWritableLocked(/*force=*/true);
                if (!mFinished)
                {
                    if (!mFinishPending || mFinishStatus.ok())
                    {
                        mFinishPending = true;
                        mFinishStatus = Status(StatusCode::CANCELLED, "stream write failed");
                    }
                    tryClaimDeferredFinishLocked(&doFinish, &finishSt);
                }
            }
            else if (mFinishPending && !mFinishStatus.ok())
            {
                mOutbox.clear();
                mOutboxBytes = 0;
                notifyControl = maybeEmitWritableLocked(/*force=*/true);
                tryClaimDeferredFinishLocked(&doFinish, &finishSt);
            }
            else if (!mOutbox.empty())
            {
                size_t const nextBytes = mOutbox.front().size();
                mWriteBuf = toBuffer(mOutbox.front());
                mOutbox.pop_front();
                mOutboxBytes = (mOutboxBytes > nextBytes) ? (mOutboxBytes - nextBytes) : 0;
                mInflightWriteBytes = nextBytes;
                mWriteStartNs = steadyNowNs();
                mWriting = true;
                writeAgain = true;
                notifyControl = maybeEmitWritableLocked(/*force=*/false);
            }
            else if (mFinishPending && !mFinished)
            {
                notifyControl = maybeEmitWritableLocked(/*force=*/true);
                tryClaimDeferredFinishLocked(&doFinish, &finishSt);
            }
            else
            {
                notifyControl = maybeEmitWritableLocked(/*force=*/false);
            }
        }
        if (notifyControl)
        {
            mState->controlCv.notify_one();
        }
        if (writeAgain)
        {
            StartWrite(&mWriteBuf);
        }
        else if (doFinish)
        {
            Finish(finishSt);
        }
    }

    void OnCancel() override
    {
        ReactorHoldGuard guard(this);
        bool doFinish = false;
        Status finishSt(StatusCode::CANCELLED, "stream cancelled");
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            mOutbox.clear();
            mOutboxBytes = 0;
            maybeEmitWritableLocked(/*force=*/true);
            if (mRegistered)
            {
                EventItem ev;
                ev.kind = EventKind::kCallCancelled;
                ev.id = mCallId;
                ev.method = mMethod;
                pushControlEventLocked(*mState, std::move(ev));
            }
            if (!mReading && !mFinished)
            {
                if (!mFinishPending || mFinishStatus.ok())
                {
                    mFinishPending = true;
                    mFinishStatus = finishSt;
                }
                tryClaimDeferredFinishLocked(&doFinish, &finishSt);
            }
        }
        mState->controlCv.notify_one();
        if (doFinish)
        {
            Finish(finishSt);
        }
    }

    void OnDone() override
    {
        bool notifyControl = false;
        {
            std::lock_guard lock(mState->mutex);
            mCtxAlive = false;
            mCtx = nullptr;
            mOutbox.clear();
            mOutboxBytes = 0;
            mInflightWriteBytes = 0;
            notifyControl = maybeEmitWritableLocked(/*force=*/true);
            if (mRegistered)
            {
                mState->serverStreams.erase(mCallId);
            }
        }
        if (notifyControl)
        {
            mState->controlCv.notify_one();
        }
        removeHold();
    }

private:
    void tryClaimDeferredFinishLocked(bool* doFinish, Status* finishSt)
    {
        if (!mFinished && mFinishPending && !mReading && !mWriting && mCancellingCount == 0)
        {
            mFinished = true;
            *doFinish = true;
            *finishSt = mFinishStatus;
        }
    }

    std::shared_ptr<SharedState> mState;
    std::string mMethod;
    std::vector<std::pair<std::string, std::string>> mMetadata;
    grpc::CallbackServerContext* mCtx = nullptr;
    bool mCtxAlive = true;
    uint32_t mCancellingCount = 0;
    bool mCancelRequested = false;
    uint64_t mCallId = 0;
    bool mReading = true;
    bool mRegistered = false;
    ByteBuffer mReqBuf;
    ByteBuffer mWriteBuf;
    std::deque<std::string> mOutbox;
    size_t mOutboxBytes = 0;
    size_t mInflightWriteBytes = 0;
    uint64_t mWriteStartNs = 0;
    uint64_t mNonOkPendingSinceNs = 0;
    bool mWriting = false;
    bool mWriterWaiting = false;
    bool mFinishPending = false;
    Status mFinishStatus = Status::OK;
    bool mCancelled = false;
    bool mFinished = false;
};

// ---------------------------------------------------------------------------
// Generic Client-Streaming Reactor (BlobService.UploadBlob)
// ---------------------------------------------------------------------------

class ClientStreamReactor final : public RefCountedReactor
{
public:
    ClientStreamReactor(std::shared_ptr<SharedState> state, std::string method, grpc::CallbackServerContext* ctx)
        : mState(std::move(state))
        , mMethod(std::move(method))
        , mMetadata(extractMetadata(ctx))
    {
        bool finishStopped = false;
        {
            std::lock_guard lock(mState->mutex);
            if (mState->stopped.load(std::memory_order_relaxed))
            {
                mReading = false;
                mFinished = true;
                finishStopped = true;
            }
            else
            {
                mCallId = mState->nextId++;
                mRegistered = true;
                mReading = true;
                ++mReadLaunchDepth;
                addHold();
                mState->clientStreams[mCallId] = this;
            }
        }
        if (finishStopped)
        {
            Finish(Status(StatusCode::UNAVAILABLE, "server stopped"));
            return;
        }
        StartRead(&mReadBuf);
        completeReadLaunch();
        removeHold();
    }

    // Must be called WITH mState->mutex held. Claims a paused StartRead() for resumption outside lock.
    bool claimPausedReadLocked()
    {
        if (!mReadPaused || mReading || mFinished || mCancelled || mHasPendingReply || mHasPendingFail
            || mState->stopped.load(std::memory_order_relaxed))
        {
            mReadPaused = false;
            return false;
        }
        mReadPaused = false;
        mReading = true;
        ++mReadLaunchDepth;
        addHold();
        return true;
    }

    void resumePausedRead()
    {
        StartRead(&mReadBuf);
        completeReadLaunch();
        removeHold();
    }

    void OnReadDone(bool ok) override
    {
        ReactorHoldGuard guard(this);
        // Copy potentially multi-MB UploadBlob chunk outside mState->mutex to keep lock hold minimal.
        std::string payload;
        if (ok)
        {
            payload = toString(mReadBuf);
        }
        bool readAgain = false;
        bool doReplyNow = false;
        bool doFailNow = false;
        bool notifyControl = false;
        Status failSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mReading = false;
            if (mFinished)
            {
                return;
            }
            if (mHasPendingReply && mReadLaunchDepth == 0)
            {
                mHasPendingReply = false;
                mFinished = true;
                mRespBuf = std::move(mPendingResp);
                doReplyNow = true;
            }
            else if (mHasPendingFail && mReadLaunchDepth == 0)
            {
                mHasPendingFail = false;
                mFinished = true;
                failSt = std::move(mPendingFailStatus);
                doFailNow = true;
            }
            else if (mHasPendingReply || mHasPendingFail)
            {
                // completeReadLaunch() will drive the deferred Finish once mReadLaunchDepth drops to 0.
                return;
            }
            else if (mCancelled || mState->stopped.load(std::memory_order_relaxed))
            {
                if (mReadLaunchDepth == 0)
                {
                    mFinished = true;
                    if (mRegistered)
                    {
                        mState->clientStreams.erase(mCallId);
                    }
                    doFailNow = true;
                    failSt = mCancelled ? Status(StatusCode::CANCELLED, "client stream cancelled")
                                        : Status(StatusCode::UNAVAILABLE, "server stopped");
                }
                else
                {
                    if (mRegistered)
                    {
                        mState->clientStreams.erase(mCallId);
                    }
                    mPendingFailStatus = mCancelled ? Status(StatusCode::CANCELLED, "client stream cancelled")
                                                    : Status(StatusCode::UNAVAILABLE, "server stopped");
                    mHasPendingFail = true;
                }
            }
            else if (!ok)
            {
                EventItem ev;
                ev.kind = EventKind::kClientStreamEof;
                ev.id = mCallId;
                ev.method = mMethod;
                if (!mSentMeta)
                {
                    ev.metadata = std::move(mMetadata);
                    mSentMeta = true;
                }
                pushControlEventLocked(*mState, std::move(ev));
                notifyControl = true;
            }
            else
            {
                EventItem ev;
                ev.kind = EventKind::kClientStreamMsg;
                ev.id = mCallId;
                ev.method = mMethod;
                ev.payload = std::move(payload);
                if (!mSentMeta)
                {
                    ev.metadata = std::move(mMetadata);
                    mSentMeta = true;
                }
                pushControlEventLocked(*mState, std::move(ev));
                notifyControl = true;
                if (isControlQueueBackpressuredLocked(*mState))
                {
                    // Pause StartRead() to exert HTTP/2 flow-control backpressure until Python
                    // drains controlEvents below low-water mark in takeControlEvents().
                    if (!mReadPaused)
                    {
                        mReadPaused = true;
                        mState->pausedClientStreamReaders.push_back(this);
                    }
                }
                else
                {
                    mReading = true;
                    ++mReadLaunchDepth;
                    addHold();
                    readAgain = true;
                }
            }
        }
        if (notifyControl)
        {
            mState->controlCv.notify_one();
        }
        if (doReplyNow)
        {
            StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
        }
        else if (doFailNow)
        {
            Finish(failSt);
        }
        else if (readAgain)
        {
            StartRead(&mReadBuf);
            completeReadLaunch();
            removeHold();
        }
    }

    // Must be called WITH mState->mutex held. Removes reactor from mState->clientStreams and
    // either finishes immediately (when no StartRead call is actively being launched) or stashes
    // the response for completeReadLaunch() to execute right after StartRead returns into gRPC.
    // Returns true if the reply was claimed and queued, false if the call was already finished/cancelled.
    bool replyLocked(std::string_view data, bool* doFinishNow)
    {
        *doFinishNow = false;
        if (mFinished || mCancelled || mHasPendingReply || mHasPendingFail)
        {
            return false;
        }
        if (mRegistered)
        {
            mState->clientStreams.erase(mCallId);
        }
        mReplied = true;
        if (mReadLaunchDepth == 0)
        {
            mFinished = true;
            mRespBuf = toBuffer(data);
            *doFinishNow = true;
        }
        else
        {
            mPendingResp = toBuffer(data);
            mHasPendingReply = true;
        }
        return true;
    }

    // Must be called WITH mState->mutex held. Removes reactor from mState->clientStreams and
    // finishes immediately unless StartRead is mid-launch (in which case completeReadLaunch()
    // drives Finish right after StartRead returns, avoiding idle-read hangs).
    void failLocked(Status status, bool* doFinishNow)
    {
        *doFinishNow = false;
        if (mFinished || mHasPendingReply || mHasPendingFail)
        {
            return;
        }
        if (mRegistered)
        {
            mState->clientStreams.erase(mCallId);
        }
        if (mReadLaunchDepth == 0)
        {
            mFinished = true;
            *doFinishNow = true;
        }
        else
        {
            mPendingFailStatus = std::move(status);
            mHasPendingFail = true;
        }
    }

    void writeAndFinishPrepared()
    {
        StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
    }

    void finishNow(Status status)
    {
        Finish(std::move(status));
    }

    void OnCancel() override
    {
        ReactorHoldGuard guard(this);
        bool doFinish = false;
        bool notifyControl = false;
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            bool const removed = mRegistered && (mState->clientStreams.erase(mCallId) > 0);
            if (removed || (mRegistered && mReplied))
            {
                EventItem ev;
                ev.kind = EventKind::kCallCancelled;
                ev.id = mCallId;
                ev.method = mMethod;
                pushControlEventLocked(*mState, std::move(ev));
                notifyControl = true;
            }
            if (!mReading && !mFinished && !mHasPendingReply && !mHasPendingFail)
            {
                if (mReadLaunchDepth == 0)
                {
                    mFinished = true;
                    doFinish = true;
                }
                else
                {
                    mPendingFailStatus = Status(StatusCode::CANCELLED, "client stream cancelled");
                    mHasPendingFail = true;
                }
            }
        }
        if (notifyControl)
        {
            mState->controlCv.notify_one();
        }
        if (doFinish)
        {
            Finish(Status(StatusCode::CANCELLED, "client stream cancelled"));
        }
    }

    void OnDone() override
    {
        {
            std::lock_guard lock(mState->mutex);
            if (mReadPaused)
            {
                mReadPaused = false;
                auto& vec = mState->pausedClientStreamReaders;
                vec.erase(std::remove(vec.begin(), vec.end(), this), vec.end());
            }
            if (mRegistered)
            {
                mState->clientStreams.erase(mCallId);
            }
        }
        removeHold();
    }

private:
    void completeReadLaunch()
    {
        bool doReplyNow = false;
        bool doFailNow = false;
        Status failSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            if (mReadLaunchDepth > 0)
            {
                --mReadLaunchDepth;
            }
            if (mReadLaunchDepth == 0 && !mFinished)
            {
                if (mHasPendingReply)
                {
                    mHasPendingReply = false;
                    mFinished = true;
                    mRespBuf = std::move(mPendingResp);
                    doReplyNow = true;
                }
                else if (mHasPendingFail)
                {
                    mHasPendingFail = false;
                    mFinished = true;
                    failSt = std::move(mPendingFailStatus);
                    doFailNow = true;
                }
            }
        }
        if (doReplyNow)
        {
            StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
        }
        else if (doFailNow)
        {
            Finish(failSt);
        }
    }

    std::shared_ptr<SharedState> mState;
    std::string mMethod;
    std::vector<std::pair<std::string, std::string>> mMetadata;
    uint64_t mCallId = 0;
    uint32_t mReadLaunchDepth = 0;
    bool mReading = true;
    bool mReadPaused = false;
    bool mRegistered = false;
    bool mSentMeta = false;
    bool mCancelled = false;
    bool mReplied = false;
    bool mFinished = false;
    bool mHasPendingReply = false;
    bool mHasPendingFail = false;
    ByteBuffer mReadBuf;
    ByteBuffer mRespBuf;
    ByteBuffer mPendingResp;
    Status mPendingFailStatus = Status::OK;
};

class UnimplementedReactor final : public grpc::ServerGenericBidiReactor
{
public:
    explicit UnimplementedReactor(std::string method)
    {
        Finish(Status(StatusCode::UNIMPLEMENTED, "unknown method: " + method));
    }

    void OnDone() override
    {
        delete this;
    }
};

// ---------------------------------------------------------------------------
// CallbackGenericService dispatcher (zero GIL on all gRPC callback threads)
// ---------------------------------------------------------------------------

class EngineGenericService final : public grpc::CallbackGenericService
{
public:
    explicit EngineGenericService(std::shared_ptr<SharedState> state)
        : mState(std::move(state))
    {
    }

    grpc::ServerGenericBidiReactor* CreateReactor(grpc::GenericCallbackServerContext* ctx) override
    {
        maybeApplyGrpcCoreAffinity(mState->grpcCoreAffinity);
        std::string const method = ctx->method();

        // 1. Standard grpc.health.v1.Health — answered directly in C++, zero GIL.
        if (method == kHealthCheckMethod)
        {
            auto st = mState;
            return new ImmediateUnaryReactor(
                [st](ByteBuffer const& reqBuf, ByteBuffer* respBuf) -> Status
                {
                    hpb::HealthCheckRequest req;
                    if (!parseFromBuffer(reqBuf, &req))
                    {
                        return Status(StatusCode::INVALID_ARGUMENT, "invalid HealthCheckRequest");
                    }
                    int healthState = 0;
                    {
                        std::lock_guard lock(st->mutex);
                        healthState = st->healthState;
                    }
                    hpb::HealthCheckResponse::ServingStatus status = hpb::HealthCheckResponse::UNKNOWN;
                    if (!mapHealthStatus(req.service(), healthState, &status))
                    {
                        return Status(StatusCode::NOT_FOUND, "unknown health service: " + req.service());
                    }
                    hpb::HealthCheckResponse resp;
                    resp.set_status(status);
                    *respBuf = serializeToBuffer(resp);
                    return Status::OK;
                });
        }
        if (method == kHealthWatchMethod)
        {
            return new HealthWatchReactor(mState);
        }

        // 2. SessionService.Stream (bidirectional streaming with C++ coalescing & backpressure).
        if (method == kSessionStreamMethod)
        {
            return new SessionReactor(mState, ctx);
        }

        // 3. ControlService
        if (method.rfind(kControlPrefix, 0) == 0)
        {
            std::string const rpc = method.substr(kControlPrefix.size());

            // Fast-path C++ Health (run_probe == false answered in C++ without GIL;
            // run_probe == true falls through to Python intake).
            if (rpc == "Health")
            {
                return new UnaryCallReactor(mState, method, ctx, /*fastControlHealth=*/true);
            }

            // Fast-path C++ GetLoad when Python has published a fresh snapshot (<2s) — zero GIL.
            if (rpc == "GetLoad")
            {
                std::string snap;
                uint64_t updatedNs = 0;
                {
                    std::lock_guard lock(mState->mutex);
                    snap = mState->cachedLoadBytes;
                    updatedNs = mState->cachedLoadUpdatedSteadyNs;
                }
                uint64_t const currentNs = steadyNowNs();
                if (!snap.empty() && updatedNs > 0 && currentNs >= updatedNs && (currentNs - updatedNs) < 2000000000ULL)
                {
                    return new ImmediateUnaryReactor(
                        [snap = std::move(snap)](ByteBuffer const& reqBuf, ByteBuffer* respBuf) -> Status
                        {
                            pb::GetLoadRequest req;
                            if (!parseFromBuffer(reqBuf, &req))
                            {
                                return Status(StatusCode::INVALID_ARGUMENT, "invalid GetLoadRequest");
                            }
                            *respBuf = toBuffer(snap);
                            return Status::OK;
                        });
                }
            }

            if (rpc == "SubscribeKvEvents")
            {
                return new ServerStreamReactor(mState, method, ctx);
            }
            if (isAllowedControlUnaryRpc(rpc))
            {
                return new UnaryCallReactor(mState, method, ctx);
            }
            return new UnimplementedReactor(method);
        }

        // 4. BlobService
        if (method.rfind(kBlobPrefix, 0) == 0)
        {
            std::string const rpc = method.substr(kBlobPrefix.size());
            if (rpc == "FetchBlob")
            {
                return new ServerStreamReactor(mState, method, ctx);
            }
            if (rpc == "UploadBlob")
            {
                return new ClientStreamReactor(mState, method, ctx);
            }
            if (rpc == "ReleaseBlobs")
            {
                return new UnaryCallReactor(mState, method, ctx);
            }
        }

        return new UnimplementedReactor(method);
    }

private:
    std::shared_ptr<SharedState> mState;
};

// ---------------------------------------------------------------------------
// Python-facing nanobind class: NativeEngineGrpcServer
// ---------------------------------------------------------------------------

class NativeEngineGrpcServer
{
public:
    NativeEngineGrpcServer(std::string const& bindAddress, int maxReceiveMessageBytes, std::string const& coreAffinity,
        int maxSendMessageBytes = -1, std::vector<ChannelArgEntry> const& extraChannelArgs = {})
        : mState(std::make_shared<SharedState>())
        , mService(mState)
    {
        mState->grpcCoreAffinity = coreAffinity;
        int const maxRecvBytes = (maxReceiveMessageBytes > 0) ? maxReceiveMessageBytes : kMaxGrpcMessageBytes;
        int const maxSendBytes = (maxSendMessageBytes > 0) ? maxSendMessageBytes : maxRecvBytes;
        mState->maxSendMsgBytes = static_cast<size_t>(maxSendBytes);

        grpc::ServerBuilder builder;
        builder.AddListeningPort(bindAddress, grpc::InsecureServerCredentials(), &mBoundPort);
        builder.RegisterCallbackGenericService(&mService);
        builder.SetMaxReceiveMessageSize(maxRecvBytes);
        builder.SetMaxSendMessageSize(maxSendBytes);
        builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIME_MS, 30000);
        builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 10000);
        builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
        builder.AddChannelArgument(GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA, 0);
        builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS, 10000);
        builder.AddChannelArgument(GRPC_ARG_HTTP2_BDP_PROBE, 1);
        builder.AddChannelArgument(GRPC_ARG_HTTP2_STREAM_LOOKAHEAD_BYTES, 4 * 1024 * 1024);
        builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);

        for (auto const& [key, value] : extraChannelArgs)
        {
            if (key.empty())
            {
                throw std::invalid_argument("extra_channel_args key must be a non-empty string");
            }
            if (key == GRPC_ARG_MAX_RECEIVE_MESSAGE_LENGTH || key == GRPC_ARG_MAX_SEND_MESSAGE_LENGTH)
            {
                continue;
            }
            if (std::holds_alternative<int>(value))
            {
                builder.AddChannelArgument(key, std::get<int>(value));
            }
            else
            {
                builder.AddChannelArgument(key, std::get<std::string>(value));
            }
        }

        mServer = builder.BuildAndStart();
        if (!mServer || mBoundPort <= 0)
        {
            throw std::runtime_error("Failed to bind NativeEngineGrpcServer on " + bindAddress);
        }
    }

    ~NativeEngineGrpcServer()
    {
        if (Py_IsInitialized() && PyGILState_Check())
        {
            nb::gil_scoped_release release;
            stop(1.0);
        }
        else
        {
            stop(1.0);
        }
    }

    int port() const
    {
        return mBoundPort;
    }

    uint64_t coalescedFrameCount() const
    {
        return mState->coalescedFrameCount.load(std::memory_order_relaxed);
    }

    nb::dict sessionStatsForTest(uint64_t streamId) const
    {
        uint64_t emittedSeq = 0;
        uint64_t consumedSeq = 0;
        size_t outboxBytes = 0;
        size_t unackedBytes = 0;
        size_t encodingBytes = 0;
        uint64_t stallSinceNs = 0;
        bool found = false;
        {
            nb::gil_scoped_release release;
            if (auto slot = findSessionSlot(streamId))
            {
                std::lock_guard slotLock(slot->mu);
                found = true;
                emittedSeq = slot->emittedFrameSeq;
                consumedSeq = slot->consumedFrameSeq;
                outboxBytes = slot->outboxBytes;
                unackedBytes = slot->unackedBytes;
                encodingBytes = slot->encodingBytes;
                stallSinceNs = slot->stallSinceNs;
            }
        }
        nb::dict out;
        out["found"] = found;
        out["emitted_frame_seq"] = emittedSeq;
        out["consumed_frame_seq"] = consumedSeq;
        out["outbox_bytes"] = outboxBytes;
        out["unacked_bytes"] = unackedBytes;
        out["encoding_bytes"] = encodingBytes;
        out["stall_since_ns"] = stallSinceNs;
        return out;
    }

    // Set C++ HealthState (updates standard grpc.health.v1 Check + active Watch streams, zero GIL).
    // DEAD is sticky: once HEALTH_STATE_DEAD is recorded, transitions back to non-DEAD are ignored.
    void setHealthState(int healthState, std::string const& message, std::string const& transferBackend,
        uint32_t activeHandoffs, std::optional<bool> executorOk = std::nullopt)
    {
        nb::gil_scoped_release release;
        std::vector<HealthWatchReactor*> toWrite;
        {
            std::lock_guard lock(mState->mutex);
            int const deadState = static_cast<int>(pb::HEALTH_STATE_DEAD);
            if (mState->healthState == deadState && healthState != deadState)
            {
                return;
            }
            if (healthState == deadState)
            {
                mState->engineDead.store(true, std::memory_order_release);
            }
            mState->healthState = healthState;
            mState->healthMessage = message;
            if (executorOk.has_value())
            {
                mState->healthExecutorOk = *executorOk && (healthState != deadState);
            }
            else if (healthState == deadState)
            {
                mState->healthExecutorOk = false;
            }
            else if (healthState == static_cast<int>(pb::HEALTH_STATE_SERVING)
                || healthState == static_cast<int>(pb::HEALTH_STATE_DEGRADED))
            {
                mState->healthExecutorOk = true;
            }
            else if (healthState == static_cast<int>(pb::HEALTH_STATE_NOT_SERVING))
            {
                // When callers omit executor_ok, treat empty or explicit drain/shutdown messages
                // as healthy draining and default any other non-empty NOT_SERVING message to unhealthy.
                auto containsLower = [](std::string_view text, std::string_view needle)
                {
                    if (needle.empty() || text.size() < needle.size())
                    {
                        return false;
                    }
                    for (size_t i = 0; i + needle.size() <= text.size(); ++i)
                    {
                        bool match = true;
                        for (size_t j = 0; j < needle.size(); ++j)
                        {
                            if (std::tolower(static_cast<unsigned char>(text[i + j]))
                                != static_cast<unsigned char>(needle[j]))
                            {
                                match = false;
                                break;
                            }
                        }
                        if (match)
                        {
                            return true;
                        }
                    }
                    return false;
                };
                mState->healthExecutorOk
                    = message.empty() || containsLower(message, "drain") || containsLower(message, "shut");
            }
            if (!transferBackend.empty())
            {
                mState->healthTransferBackend = transferBackend;
            }
            mState->activeHandoffs = activeHandoffs;
            for (auto* w : mState->healthWatchers)
            {
                w->notifyStateLocked(healthState, toWrite);
            }
        }
        for (auto* w : toWrite)
        {
            w->startPreparedWrite();
            w->removeHold();
        }
    }

    // Publish serialized LoadInfo snapshot for zero-GIL GetLoad fast path (empty clears cache).
    // When refreshTimestamp is false (counter-only republish), preserve the original steady TTL
    // timestamp so stale KV metrics still expire on schedule.
    void setLoadSnapshot(nb::bytes const& data, bool refreshTimestamp = true)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        std::lock_guard lock(mState->mutex);
        if (copy.empty())
        {
            mState->cachedLoadBytes.clear();
            mState->cachedLoadUpdatedSteadyNs = 0;
            return;
        }
        mState->cachedLoadBytes = std::move(copy);
        if (refreshTimestamp || mState->cachedLoadUpdatedSteadyNs == 0)
        {
            mState->cachedLoadUpdatedSteadyNs = steadyNowNs();
        }
    }

    nb::dict loadSnapshotMetaForTest() const
    {
        size_t size = 0;
        uint64_t updatedNs = 0;
        {
            nb::gil_scoped_release release;
            std::lock_guard lock(mState->mutex);
            size = mState->cachedLoadBytes.size();
            updatedNs = mState->cachedLoadUpdatedSteadyNs;
        }
        nb::dict out;
        out["size"] = size;
        out["updated_steady_ns"] = updatedNs;
        return out;
    }

    void ageLoadSnapshotForTest(uint64_t ageNs)
    {
        nb::gil_scoped_release release;
        std::lock_guard lock(mState->mutex);
        if (mState->cachedLoadUpdatedSteadyNs > ageNs)
        {
            mState->cachedLoadUpdatedSteadyNs -= ageNs;
        }
        else if (mState->cachedLoadUpdatedSteadyNs > 0)
        {
            mState->cachedLoadUpdatedSteadyNs = 1;
        }
    }

    void setServerStreamMaxOutboxBytesForTest(size_t maxBytes)
    {
        nb::gil_scoped_release release;
        bool notifyControl = false;
        {
            std::lock_guard lock(mState->mutex);
            mState->serverStreamMaxOutboxBytes = (maxBytes > 0) ? maxBytes : kServerStreamMaxOutboxBytes;
            for (auto& [id, r] : mState->serverStreams)
            {
                if (r->maybeEmitWritableLocked(/*force=*/false))
                {
                    notifyControl = true;
                }
            }
        }
        if (notifyControl)
        {
            mState->controlCv.notify_one();
        }
    }

    // Configure per-session C++ coalescing & backpressure limits after SessionOpen.
    void configureSession(uint64_t streamId, uint32_t maxRowsPerFrame, uint32_t maxFrameBytes,
        uint32_t mergeUnconsumedFrames, uint64_t mergeUnconsumedBytes, uint64_t hardUnconsumedBytes,
        uint32_t stallTimeoutMs)
    {
        nb::gil_scoped_release release;
        auto slot = findSessionSlot(streamId);
        if (!slot)
        {
            return;
        }
        std::lock_guard slotLock(slot->mu);
        slot->maxRowsPerFrame = maxRowsPerFrame;
        slot->maxFrameBytes = maxFrameBytes;
        slot->mergeUnconsumedFrames = mergeUnconsumedFrames;
        slot->mergeUnconsumedBytes = mergeUnconsumedBytes;
        slot->hardUnconsumedBytes = hardUnconsumedBytes;
        slot->stallTimeoutMs = stallTimeoutMs;
    }

    // Poll next batch of SessionService events (blocks without GIL up to timeout seconds).
    // Also sweeps active sessions for stall timeouts and resumes any session readers
    // paused by inbound queue backpressure once sessionEvents drains below low-water mark.
    nb::object takeSessionEvents(std::optional<double> timeout)
    {
        std::deque<EventItem> batch;
        std::vector<SessionReactor*> pausedCandidates;
        std::vector<SessionReactor*> readersToResume;
        std::vector<SessionReactor*> stalledToCancel;
        std::vector<std::pair<SessionReactor*, Status>> stalledToFinish;
        bool stoppedEmpty = false;
        {
            nb::gil_scoped_release release;
            std::vector<std::shared_ptr<SessionSlot>> sessionSnapshot;
            {
                std::unique_lock lock(mState->mutex);
                auto pred = [this] { return !mState->sessionEvents.empty() || mState->stopped.load(); };
                if (timeout.has_value())
                {
                    auto dur = clampTimeoutNs(*timeout, 0.0, 86400.0);
                    mState->eventCv.wait_for(lock, dur, pred);
                }
                else
                {
                    mState->eventCv.wait(lock, pred);
                }
                // Snapshot active session shared_ptrs under mState->mutex ONLY, then release
                // mState->mutex before locking each slot->mu for stall-timeout enforcement.
                if (!mState->stopped.load(std::memory_order_relaxed) && !mState->sessions.empty())
                {
                    sessionSnapshot.reserve(mState->sessions.size());
                    for (auto const& [id, slot] : mState->sessions)
                    {
                        if (slot)
                        {
                            sessionSnapshot.push_back(slot);
                        }
                    }
                }
                if (mState->sessionEvents.empty() && mState->stopped.load())
                {
                    stoppedEmpty = true;
                }
                else
                {
                    batch.swap(mState->sessionEvents);
                    mState->sessionEventsBytes = 0;
                    if (!mState->pausedSessionReaders.empty() && mState->sessionEvents.size() <= kResumeInboundEvents
                        && mState->sessionEventsBytes <= kResumeInboundBytes)
                    {
                        pausedCandidates.swap(mState->pausedSessionReaders);
                    }
                }
            }

            // Periodically enforce slow-consumer stall timeouts across active sessions and
            // unwind closing slots whose in-flight StartWrite stayed stuck past the non-OK grace.
            std::vector<EventItem> sweepEvents;
            bool const engineDeadNow = mState->engineDead.load(std::memory_order_acquire);
            for (auto const& slot : sessionSnapshot)
            {
                std::lock_guard slotLock(slot->mu);
                if (slot->reactor == nullptr)
                {
                    continue;
                }
                if (slot->closing && slot->finishWithStatus && !slot->finishStatus.ok())
                {
                    bool doCancelCtx = false;
                    if (slot->reactor->checkClosingStalledWriteLocked(&doCancelCtx) && doCancelCtx)
                    {
                        slot->reactor->addHold();
                        stalledToCancel.push_back(slot->reactor);
                    }
                    continue;
                }
                if (engineDeadNow || slot->closing || slot->finishWithStatus)
                {
                    continue;
                }
                if (slot->stallTimeoutMs == 0 && slot->hardUnconsumedBytes == 0)
                {
                    continue;
                }
                bool doCancelCtx = false;
                if (slot->reactor->enforceSlowConsumerLocked(&doCancelCtx, &sweepEvents))
                {
                    if (doCancelCtx)
                    {
                        slot->reactor->addHold();
                        stalledToCancel.push_back(slot->reactor);
                    }
                    else
                    {
                        bool doWrite = false;
                        bool doFinish = false;
                        Status finishSt = Status::OK;
                        // enforceSlowConsumerLocked() emptied slot->outbox and set finishWithStatus
                        // (non-OK), so no coalescing batch or write can be produced here.
                        SessionReactor::CoalesceBatch unusedBatch;
                        slot->reactor->prepareNextLocked(
                            &doWrite, &doFinish, &finishSt, nullptr, &sweepEvents, &unusedBatch);
                        if (doFinish)
                        {
                            slot->reactor->addHold();
                            stalledToFinish.emplace_back(slot->reactor, std::move(finishSt));
                        }
                    }
                }
            }
            if (!sweepEvents.empty())
            {
                if (!stoppedEmpty)
                {
                    for (auto& ev : sweepEvents)
                    {
                        batch.push_back(std::move(ev));
                    }
                }
                else
                {
                    emitSessionEvents(*mState, sweepEvents);
                }
            }

            // Claim paused session readers under each session's own slot->mu (outside mState->mutex),
            // releasing the queue hold carried in pausedSessionReaders.
            for (auto* r : pausedCandidates)
            {
                if (r->tryClaimPausedRead())
                {
                    readersToResume.push_back(r);
                }
                r->removeHold();
            }

            for (auto* r : stalledToCancel)
            {
                r->tryCancelContext();
                r->removeHold();
            }
            for (auto& [r, st] : stalledToFinish)
            {
                r->finishNow(std::move(st));
                r->removeHold();
            }
            for (auto* r : readersToResume)
            {
                r->resumePausedRead();
            }
        }
        if (stoppedEmpty)
        {
            return nb::none();
        }
        return eventsToPython(batch);
    }

    // Poll next batch of ControlService / BlobService events (blocks without GIL up to timeout seconds).
    // Resumes any paused ClientStreamReactor readers once controlEvents drains below low-water mark.
    nb::object takeControlEvents(std::optional<double> timeout)
    {
        std::deque<EventItem> batch;
        std::vector<ClientStreamReactor*> readersToResume;
        std::vector<ServerStreamReactor*> stalledServerStreams;
        bool stoppedEmpty = false;
        {
            nb::gil_scoped_release release;
            {
                std::unique_lock lock(mState->mutex);
                auto pred = [this] { return !mState->controlEvents.empty() || mState->stopped.load(); };
                if (timeout.has_value())
                {
                    auto dur = clampTimeoutNs(*timeout, 0.0, 86400.0);
                    mState->controlCv.wait_for(lock, dur, pred);
                }
                else
                {
                    mState->controlCv.wait(lock, pred);
                }
                if (!mState->stopped.load(std::memory_order_relaxed))
                {
                    for (auto& [id, r] : mState->serverStreams)
                    {
                        bool cancelCtx = false;
                        if (r->checkPendingNonOkStalledLocked(&cancelCtx) && cancelCtx)
                        {
                            stalledServerStreams.push_back(r);
                        }
                    }
                }
                if (mState->controlEvents.empty() && mState->stopped.load())
                {
                    stoppedEmpty = true;
                }
                else
                {
                    batch.swap(mState->controlEvents);
                    mState->controlEventsBytes = 0;
                    if (!mState->pausedClientStreamReaders.empty()
                        && mState->controlEvents.size() <= kResumeInboundEvents
                        && mState->controlEventsBytes <= kResumeInboundBytes)
                    {
                        std::vector<ClientStreamReactor*> paused;
                        paused.swap(mState->pausedClientStreamReaders);
                        for (auto* r : paused)
                        {
                            if (r->claimPausedReadLocked())
                            {
                                readersToResume.push_back(r);
                            }
                        }
                    }
                }
            }
            for (auto* r : readersToResume)
            {
                r->resumePausedRead();
            }
            for (auto* r : stalledServerStreams)
            {
                r->tryCancelContext();
                r->removeHold();
            }
        }
        if (stoppedEmpty)
        {
            return nb::none();
        }
        return eventsToPython(batch);
    }

    // Copy Python bytes while holding the GIL, then release the GIL before acquiring locks or
    // invoking gRPC StartWrite/Finish.
    bool sendSessionMessage(
        uint64_t streamId, nb::bytes const& data, bool isFrame, bool isNoticeBarrier, bool isEngineDead)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        bool const effectiveEngineDead = isEngineDead || (isNoticeBarrier && peekEngineDeadNoticeWire(copy));
        if (effectiveEngineDead)
        {
            mState->engineDead.store(true, std::memory_order_release);
        }
        // Zero-allocation wire peek of frame_seq outside locks so single-frame hot path
        // does not parse protobuf under any mutex.
        uint64_t peekedSeq = 0;
        if (isFrame)
        {
            peekFrameSeqWire(copy, &peekedSeq);
        }
        auto slot = findSessionSlot(streamId);
        if (!slot)
        {
            return false;
        }
        SessionReactor* reactor = nullptr;
        bool accepted = true;
        SessionReactor::OutboundAction action;
        {
            std::lock_guard slotLock(slot->mu);
            if (slot->closing || slot->reactor == nullptr)
            {
                return false;
            }
            OutboundSessionMsg msg;
            msg.byteSize = copy.size();
            bool const msgNonEmpty = !copy.empty();
            msg.serialized = std::move(copy);
            msg.isFrame = isFrame;
            msg.isEngineDead = effectiveEngineDead;
            msg.frameSeq = peekedSeq;
            size_t const unsentSizeBefore = slot->unsentMessages.size();
            slot->outboxBytes += msg.byteSize;
            slot->outbox.push_back(std::move(msg));
            reactor = slot->reactor;
            reactor->prepareNextLocked(&action);
            if (slot->closing)
            {
                // Slow-consumer backpressure aborted this session on this enqueue: return false so
                // Python stops enqueuing immediately and retains ownership of this failed frame.
                // Remove the current frame from unsentMessages if stashUnsentOutboxLocked() just
                // appended it so Python does not receive it twice via send_session_message()==False
                // and drain_unsent_session_messages().
                if (isFrame && msgNonEmpty && slot->unsentMessages.size() > unsentSizeBefore)
                {
                    slot->unsentMessages.pop_back();
                }
                accepted = false;
            }
            if (action.needsReactorCall())
            {
                reactor->addHold();
            }
        }
        emitSessionEvents(*mState, action.pendingEvents);
        if (action.needsReactorCall())
        {
            reactor->executeOutboundAction(std::move(action), /*releaseHold=*/true);
        }
        return accepted;
    }

    void finishSession(uint64_t streamId, int grpcCode, std::string const& message)
    {
        nb::gil_scoped_release release;
        auto slot = findSessionSlot(streamId);
        if (!slot)
        {
            return;
        }
        SessionReactor* reactor = nullptr;
        SessionReactor::OutboundAction action;
        {
            std::lock_guard slotLock(slot->mu);
            if (slot->reactor == nullptr)
            {
                return;
            }
            slot->closing = true;
            bool const hasPriorNonOk = slot->finishWithStatus && slot->finishStatus.error_code() != StatusCode::OK;
            slot->finishWithStatus = true;
            if (grpcCode != 0)
            {
                // Preserve an existing C++ slow-consumer / transport error status only if caller is
                // merely reporting generic CANCELLED; otherwise apply the explicit non-OK status.
                if (!hasPriorNonOk || static_cast<StatusCode>(grpcCode) != StatusCode::CANCELLED)
                {
                    slot->finishStatus = Status(static_cast<StatusCode>(grpcCode), message);
                }
                // Error aborts preserve unsent frames for Python handoff release and drop outbox.
                slot->drainOutboxBeforeFinish = false;
                stashUnsentOutboxLocked(*slot);
                slot->reactor->overridePendingFinishStatusLocked(slot->finishStatus, &action.doCancelCtx);
            }
            else if (!hasPriorNonOk)
            {
                slot->finishStatus = Status::OK;
            }
            reactor = slot->reactor;
            reactor->prepareNextLocked(&action);
            if (action.needsReactorCall())
            {
                reactor->addHold();
            }
        }
        emitSessionEvents(*mState, action.pendingEvents);
        if (action.needsReactorCall())
        {
            reactor->executeOutboundAction(std::move(action), /*releaseHold=*/true);
        }
    }

    nb::list drainUnsentSessionMessages(uint64_t streamId)
    {
        std::vector<std::string> drained;
        {
            nb::gil_scoped_release release;
            if (auto slot = findSessionSlot(streamId))
            {
                std::lock_guard slotLock(slot->mu);
                bool const nonOkClosing = slot->closing && slot->finishStatus.error_code() != StatusCode::OK
                    && !slot->drainOutboxBeforeFinish;
                if (nonOkClosing || slot->detached)
                {
                    stashUnsentOutboxLocked(*slot);
                }
                if (!slot->unsentMessages.empty())
                {
                    drained.insert(drained.end(), std::make_move_iterator(slot->unsentMessages.begin()),
                        std::make_move_iterator(slot->unsentMessages.end()));
                    slot->unsentMessages.clear();
                }
            }
        }
        nb::list out;
        for (auto const& raw : drained)
        {
            out.append(nb::bytes(raw.data(), raw.size()));
        }
        return out;
    }

    bool replyUnary(uint64_t callId, nb::bytes const& data)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        UnaryCallReactor* reactor = nullptr;
        ClientStreamReactor* clientStream = nullptr;
        bool finishClientStreamNow = false;
        bool committed = false;
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->unaryCalls.find(callId);
            if (it != mState->unaryCalls.end())
            {
                UnaryCallReactor* cand = it->second;
                mState->unaryCalls.erase(it);
                if (cand->claimFinishLocked())
                {
                    reactor = cand;
                    committed = true;
                }
            }
            else
            {
                auto cit = mState->clientStreams.find(callId);
                if (cit != mState->clientStreams.end())
                {
                    clientStream = cit->second;
                    if (clientStream->replyLocked(copy, &finishClientStreamNow))
                    {
                        committed = true;
                        if (finishClientStreamNow)
                        {
                            clientStream->addHold();
                        }
                    }
                }
            }
        }
        if (reactor != nullptr)
        {
            reactor->reply(copy);
            reactor->removeHold();
        }
        else if (clientStream != nullptr && finishClientStreamNow)
        {
            clientStream->writeAndFinishPrepared();
            clientStream->removeHold();
        }
        return committed;
    }

    void failCall(uint64_t callId, int grpcCode, std::string const& message)
    {
        nb::gil_scoped_release release;
        UnaryCallReactor* unary = nullptr;
        ClientStreamReactor* cstream = nullptr;
        ServerStreamReactor* sstream = nullptr;
        bool finishCstreamNow = false;
        bool finishSstream = false;
        bool cancelSstreamCtx = false;
        bool notifyControl = false;
        Status st(static_cast<StatusCode>(grpcCode), message);
        {
            std::lock_guard lock(mState->mutex);
            if (auto it = mState->unaryCalls.find(callId); it != mState->unaryCalls.end())
            {
                UnaryCallReactor* cand = it->second;
                mState->unaryCalls.erase(it);
                if (cand->claimFinishLocked())
                {
                    unary = cand;
                }
            }
            else if (auto cit = mState->clientStreams.find(callId); cit != mState->clientStreams.end())
            {
                cstream = cit->second;
                cstream->failLocked(st, &finishCstreamNow);
                if (finishCstreamNow)
                {
                    cstream->addHold();
                }
            }
            else if (auto sit = mState->serverStreams.find(callId); sit != mState->serverStreams.end())
            {
                sstream = sit->second;
                sstream->requestFinishLocked(
                    st, &finishSstream, &cancelSstreamCtx, /*forceImmediateCancel=*/false, &notifyControl);
            }
        }
        if (notifyControl)
        {
            mState->controlCv.notify_one();
        }
        if (unary != nullptr)
        {
            unary->fail(st);
            unary->removeHold();
        }
        else if (cstream != nullptr && finishCstreamNow)
        {
            cstream->finishNow(st);
            cstream->removeHold();
        }
        else if (sstream != nullptr && finishSstream)
        {
            sstream->finishNow(st);
            sstream->removeHold();
        }
        else if (sstream != nullptr && cancelSstreamCtx)
        {
            sstream->tryCancelContext();
            sstream->removeHold();
        }
    }

    int sendServerStream(uint64_t callId, nb::bytes const& data)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        ServerStreamReactor* reactor = nullptr;
        bool shouldWrite = false;
        int result = kServerStreamSendClosed;
        {
            std::lock_guard lock(mState->mutex);
            if (mState->stopped.load(std::memory_order_acquire))
            {
                return kServerStreamSendClosed;
            }
            auto it = mState->serverStreams.find(callId);
            if (it == mState->serverStreams.end())
            {
                return kServerStreamSendClosed;
            }
            reactor = it->second;
            if (!reactor->isAcceptingWritesLocked())
            {
                return kServerStreamSendClosed;
            }
            if (!reactor->canAcceptWriteLocked(mState->serverStreamMaxOutboxBytes))
            {
                reactor->markWriterWaitingLocked();
                return kServerStreamSendFull;
            }
            result = reactor->enqueueWriteLocked(std::move(copy), &shouldWrite) ? kServerStreamSendQueued
                                                                                : kServerStreamSendClosed;
        }
        if (shouldWrite && reactor != nullptr)
        {
            reactor->startPreparedWrite();
            reactor->removeHold();
        }
        return result;
    }

    void finishServerStream(uint64_t callId, int grpcCode, std::string const& message)
    {
        nb::gil_scoped_release release;
        ServerStreamReactor* reactor = nullptr;
        bool shouldFinish = false;
        bool shouldCancelCtx = false;
        bool notifyControl = false;
        Status st = (grpcCode == 0) ? Status::OK : Status(static_cast<StatusCode>(grpcCode), message);
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->serverStreams.find(callId);
            if (it == mState->serverStreams.end())
            {
                return;
            }
            reactor = it->second;
            reactor->requestFinishLocked(
                st, &shouldFinish, &shouldCancelCtx, /*forceImmediateCancel=*/false, &notifyControl);
        }
        if (notifyControl)
        {
            mState->controlCv.notify_one();
        }
        if (shouldFinish && reactor != nullptr)
        {
            reactor->finishNow(st);
            reactor->removeHold();
        }
        else if (shouldCancelCtx && reactor != nullptr)
        {
            reactor->tryCancelContext();
            reactor->removeHold();
        }
    }

    void stop(double graceSeconds)
    {
        std::unique_ptr<grpc::Server> server;
        {
            std::unique_lock stopLock(mStopMutex);
            if (mStopDone)
            {
                return;
            }
            if (!mServer)
            {
                // Another thread already claimed shutdown and is running Shutdown()/Wait().
                // Wait until it completes before returning so ~NativeEngineGrpcServer() cannot destroy
                // mService while gRPC callback threads are still active.
                mStopCv.wait(stopLock, [this] { return mStopDone; });
                return;
            }
            server = std::move(mServer);
        }

        // RAII guard ensures mStopDone is signalled even if any unexpected exception unwinds stop().
        struct StopDoneNotifier
        {
            std::mutex& mutex;
            std::condition_variable& cv;
            bool& done;

            ~StopDoneNotifier() noexcept
            {
                {
                    std::lock_guard lock(mutex);
                    done = true;
                }
                cv.notify_all();
            }
        } stopDoneGuard{mStopMutex, mStopCv, mStopDone};

        auto const deadline = std::chrono::system_clock::now() + clampTimeoutNs(graceSeconds, 0.1, 86400.0);
        Status const shutdownStatus(StatusCode::UNAVAILABLE, "server shutting down");

        std::vector<HealthWatchReactor*> watchersToFinish;
        std::vector<UnaryCallReactor*> unariesToFail;
        std::vector<ClientStreamReactor*> cstreamsToFinish;
        std::vector<std::pair<ServerStreamReactor*, Status>> sstreamsToFinish;
        std::vector<ServerStreamReactor*> sstreamsToCancel;
        std::vector<SessionReactor*> pausedSessionsToRelease;
        std::vector<std::shared_ptr<SessionSlot>> sessionSnapshot;
        std::vector<SessionReactor*> sessionsToWrite;
        std::vector<std::pair<SessionReactor*, SessionReactor::CoalesceBatch>> sessionsToCoalesce;
        std::vector<std::pair<SessionReactor*, Status>> sessionsToFinish;
        std::vector<SessionReactor*> sessionsToCancel;
        {
            std::lock_guard lock(mState->mutex);
            mState->stopped.store(true, std::memory_order_release);
            // Drain paused-reader lists on shutdown so no stale pointers linger; release session
            // queue holds outside mState->mutex below.
            pausedSessionsToRelease.swap(mState->pausedSessionReaders);
            mState->pausedClientStreamReaders.clear();
            for (auto* w : mState->healthWatchers)
            {
                w->stopLocked(watchersToFinish);
            }
            for (auto& [id, r] : mState->unaryCalls)
            {
                if (r->claimFinishLocked())
                {
                    unariesToFail.push_back(r);
                }
            }
            mState->unaryCalls.clear();
            std::vector<ClientStreamReactor*> activeClientStreams;
            activeClientStreams.reserve(mState->clientStreams.size());
            for (auto& [id, r] : mState->clientStreams)
            {
                activeClientStreams.push_back(r);
            }
            for (auto* r : activeClientStreams)
            {
                bool fin = false;
                r->failLocked(shutdownStatus, &fin);
                if (fin)
                {
                    r->addHold();
                    cstreamsToFinish.push_back(r);
                }
            }
            mState->clientStreams.clear();
            for (auto& [id, r] : mState->serverStreams)
            {
                bool fin = false;
                bool cancelCtx = false;
                r->requestFinishLocked(shutdownStatus, &fin, &cancelCtx, /*forceImmediateCancel=*/true);
                if (fin)
                {
                    sstreamsToFinish.emplace_back(r, shutdownStatus);
                }
                else if (cancelCtx)
                {
                    sstreamsToCancel.push_back(r);
                }
            }
            // Snapshot session shared_ptrs under mState->mutex ONLY, then release mState->mutex
            // before locking each slot->mu (strict lock ordering invariant).
            sessionSnapshot.reserve(mState->sessions.size());
            for (auto const& [id, slot] : mState->sessions)
            {
                if (slot)
                {
                    sessionSnapshot.push_back(slot);
                }
            }
            mState->eventCv.notify_all();
            mState->controlCv.notify_all();
        }
        for (auto* r : pausedSessionsToRelease)
        {
            r->removeHold();
        }
        std::vector<EventItem> shutdownSessionEvents;
        for (auto const& slot : sessionSnapshot)
        {
            std::lock_guard slotLock(slot->mu);
            // Preserve any queued DRAINING / ENGINE_DEAD notice or tail frames already in
            // slot->outbox so they drain cleanly before server->Shutdown(deadline) forces close.
            // If no explicit status was set by finish_session(), finish with UNAVAILABLE once
            // pending outbound drains (so frontends never mistake a forced shutdown cut-off for
            // a clean OK end-of-stream).
            slot->closing = true;
            if (!slot->finishWithStatus)
            {
                slot->finishWithStatus = true;
                slot->finishStatus = shutdownStatus;
                // Drain any already-queued DRAINING notice / terminal frames before closing with
                // UNAVAILABLE, so clients receive queued frames and still observe UNAVAILABLE (not OK)
                // when the session is force-closed by server shutdown.
                slot->drainOutboxBeforeFinish = !slot->outbox.empty() || slot->encodingBytes > 0
                    || (slot->reactor != nullptr && slot->reactor->isWritingLocked());
            }
            if (slot->reactor != nullptr)
            {
                bool doWrite = false;
                bool doFinish = false;
                bool doCancelCtx = false;
                Status finishSt = Status::OK;
                SessionReactor::CoalesceBatch coalesceBatch;
                slot->reactor->prepareNextLocked(
                    &doWrite, &doFinish, &finishSt, &doCancelCtx, &shutdownSessionEvents, &coalesceBatch);
                if (!doCancelCtx)
                {
                    slot->reactor->checkClosingStalledWriteLocked(&doCancelCtx, /*forceImmediateNonOk=*/true);
                }
                if (doCancelCtx)
                {
                    slot->reactor->addHold();
                    sessionsToCancel.push_back(slot->reactor);
                }
                if (!coalesceBatch.items.empty())
                {
                    slot->reactor->addHold();
                    sessionsToCoalesce.emplace_back(slot->reactor, std::move(coalesceBatch));
                }
                else if (doWrite)
                {
                    slot->reactor->addHold();
                    sessionsToWrite.push_back(slot->reactor);
                }
                else if (doFinish)
                {
                    slot->reactor->addHold();
                    sessionsToFinish.emplace_back(slot->reactor, std::move(finishSt));
                }
            }
        }
        emitSessionEvents(*mState, shutdownSessionEvents);
        for (auto* w : watchersToFinish)
        {
            w->finishOk();
            w->removeHold();
        }
        for (auto* r : unariesToFail)
        {
            r->fail(shutdownStatus);
            r->removeHold();
        }
        for (auto* r : cstreamsToFinish)
        {
            r->finishNow(shutdownStatus);
            r->removeHold();
        }
        for (auto& [r, st] : sstreamsToFinish)
        {
            r->finishNow(st);
            r->removeHold();
        }
        for (auto* r : sstreamsToCancel)
        {
            r->tryCancelContext();
            r->removeHold();
        }
        for (auto* r : sessionsToCancel)
        {
            r->tryCancelContext();
            r->removeHold();
        }
        for (auto& [r, batch] : sessionsToCoalesce)
        {
            r->runCoalescedWrite(std::move(batch));
            r->removeHold();
        }
        for (auto* r : sessionsToWrite)
        {
            r->startPreparedWrite();
            r->removeHold();
        }
        for (auto& [r, st] : sessionsToFinish)
        {
            r->finishNow(std::move(st));
            r->removeHold();
        }

        server->Shutdown(deadline);
        server->Wait();
    }

private:
    std::shared_ptr<SessionSlot> findSessionSlot(uint64_t streamId) const
    {
        std::lock_guard lock(mState->mutex);
        auto it = mState->sessions.find(streamId);
        return (it != mState->sessions.end()) ? it->second : nullptr;
    }

    static nb::object stringToPyTextOrBytes(std::string const& value, bool forceBytes)
    {
        if (forceBytes)
        {
            return nb::bytes(value.data(), value.size());
        }
        PyObject* decoded = PyUnicode_DecodeUTF8(value.data(), static_cast<Py_ssize_t>(value.size()), "strict");
        if (decoded != nullptr)
        {
            return nb::steal<nb::object>(decoded);
        }
        PyErr_Clear();
        return nb::bytes(value.data(), value.size());
    }

    static nb::list eventsToPython(std::deque<EventItem> const& batch)
    {
        nb::list out;
        for (auto const& ev : batch)
        {
            nb::list metaList;
            for (auto const& [k, v] : ev.metadata)
            {
                bool const isBinary = k.size() >= 4 && k.compare(k.size() - 4, 4, "-bin") == 0;
                nb::object pyKey = stringToPyTextOrBytes(k, /*forceBytes=*/false);
                nb::object pyVal = stringToPyTextOrBytes(v, /*forceBytes=*/isBinary);
                metaList.append(nb::make_tuple(std::move(pyKey), std::move(pyVal)));
            }
            nb::object pyMethod = stringToPyTextOrBytes(ev.method, /*forceBytes=*/false);
            out.append(nb::make_tuple(static_cast<int>(ev.kind), ev.id, std::move(pyMethod),
                nb::bytes(ev.payload.data(), ev.payload.size()), metaList));
        }
        return out;
    }

    std::shared_ptr<SharedState> mState;
    EngineGenericService mService;
    std::mutex mStopMutex;
    std::condition_variable mStopCv;
    bool mStopDone = false;
    std::unique_ptr<grpc::Server> mServer;
    int mBoundPort = 0;
};

} // namespace

void initBindings(nb::module_& m)
{
    for (auto const& entry : kEventKindExports)
    {
        m.attr(entry.pyAttr) = static_cast<int>(entry.kind);
    }

    m.def(
        "_peek_frame_seq_for_test",
        [](nb::bytes const& raw) -> nb::object
        {
            uint64_t seq = 0;
            if (!peekFrameSeqWire(std::string_view(raw.c_str(), raw.size()), &seq))
            {
                return nb::none();
            }
            return nb::int_(seq);
        },
        nb::arg("raw"), "Test helper exposing the zero-allocation ServerMessage.frame.frame_seq wire peeker.");

    m.def(
        "_peek_engine_dead_notice_for_test",
        [](nb::bytes const& raw) -> bool
        { return peekEngineDeadNoticeWire(std::string_view(raw.c_str(), raw.size())); },
        nb::arg("raw"),
        "Test helper exposing the zero-allocation ServerMessage.notice.kind == ENGINE_DEAD wire peeker.");

    m.def(
        "_peek_client_consumed_frame_seq_for_test",
        [](nb::bytes const& raw) -> uint64_t
        { return peekClientConsumedFrameSeqWire(std::string_view(raw.c_str(), raw.size())); },
        nb::arg("raw"), "Test helper exposing the zero-allocation ClientMessage consumed_frame_seq wire peeker.");

    m.def(
        "_coalesce_frames_for_test",
        [](nb::bytes const& dstFrameBytes, nb::bytes const& srcFrameBytes, uint32_t maxRows,
            uint32_t maxBytes) -> nb::object
        {
            pb::Frame dst;
            pb::Frame src;
            if (!dst.ParseFromArray(dstFrameBytes.c_str(), static_cast<int>(dstFrameBytes.size()))
                || !src.ParseFromArray(srcFrameBytes.c_str(), static_cast<int>(srcFrameBytes.size())))
            {
                throw std::invalid_argument("Failed to parse protobuf Frame bytes");
            }
            if (!coalesceFrameInto(dst, src, maxRows, maxBytes))
            {
                return nb::none();
            }
            std::string const out = dst.SerializeAsString();
            return nb::bytes(out.data(), out.size());
        },
        nb::arg("dst_frame_bytes"), nb::arg("src_frame_bytes"), nb::arg("max_rows") = 0U, nb::arg("max_bytes") = 0U,
        "Test helper exposing C++ coalesceFrameInto (including in-row pure-decode folding).");

    nb::class_<NativeEngineGrpcServer>(m, "NativeEngineGrpcServer",
        "Rank-0 C++ gRPC Callback server for trtllm.engine.v1 via nanobind. "
        "All gRPC network I/O, grpc.health.v1, backlog frame coalescing, and consumed_frame_seq "
        "backpressure run on C++ callback threads without holding the Python GIL.")
        .def(
            "__init__",
            [](NativeEngineGrpcServer* self, std::string const& bindAddress, int maxReceiveMessageBytes,
                std::string const& coreAffinity, int maxSendMessageBytes, nb::object extraChannelArgsObj)
            {
                std::vector<ChannelArgEntry> parsedArgs;
                if (!extraChannelArgsObj.is_none())
                {
                    PyObject* seqPtr = extraChannelArgsObj.ptr();
                    if (!PySequence_Check(seqPtr) || PyUnicode_Check(seqPtr) || PyBytes_Check(seqPtr))
                    {
                        throw std::invalid_argument("extra_channel_args must be a sequence of (str, int | str) pairs");
                    }
                    Py_ssize_t const nItems = PySequence_Size(seqPtr);
                    if (nItems < 0)
                    {
                        throw nb::python_error();
                    }
                    parsedArgs.reserve(static_cast<size_t>(nItems));
                    for (Py_ssize_t i = 0; i < nItems; ++i)
                    {
                        PyObject* rawItem = PySequence_GetItem(seqPtr, i);
                        if (rawItem == nullptr)
                        {
                            throw nb::python_error();
                        }
                        nb::object itemObj = nb::steal<nb::object>(rawItem);
                        PyObject* itemPtr = itemObj.ptr();
                        if (!PySequence_Check(itemPtr) || PyUnicode_Check(itemPtr) || PyBytes_Check(itemPtr))
                        {
                            throw std::invalid_argument(
                                "extra_channel_args entries must be 2-element (str, int | str) tuples");
                        }
                        Py_ssize_t const pairLen = PySequence_Size(itemPtr);
                        if (pairLen < 0)
                        {
                            throw nb::python_error();
                        }
                        if (pairLen != 2)
                        {
                            throw std::invalid_argument("extra_channel_args entries must have length 2: (key, value)");
                        }
                        PyObject* rawKey = PySequence_GetItem(itemPtr, 0);
                        if (rawKey == nullptr)
                        {
                            throw nb::python_error();
                        }
                        nb::object keyObj = nb::steal<nb::object>(rawKey);
                        PyObject* rawVal = PySequence_GetItem(itemPtr, 1);
                        if (rawVal == nullptr)
                        {
                            throw nb::python_error();
                        }
                        nb::object valObj = nb::steal<nb::object>(rawVal);

                        if (!PyUnicode_Check(keyObj.ptr()))
                        {
                            throw std::invalid_argument("extra_channel_args key must be str");
                        }
                        Py_ssize_t keyLen = 0;
                        char const* keyChars = PyUnicode_AsUTF8AndSize(keyObj.ptr(), &keyLen);
                        if (keyChars == nullptr)
                        {
                            throw nb::python_error();
                        }
                        if (keyLen <= 0)
                        {
                            throw std::invalid_argument("extra_channel_args key must be a non-empty str");
                        }
                        std::string key(keyChars, static_cast<size_t>(keyLen));

                        PyObject* valPtr = valObj.ptr();
                        if (PyBool_Check(valPtr))
                        {
                            throw std::invalid_argument(
                                "extra_channel_args value for '" + key + "' must be int or str, not bool");
                        }
                        if (PyLong_Check(valPtr))
                        {
                            int overflow = 0;
                            long long const rawInt = PyLong_AsLongLongAndOverflow(valPtr, &overflow);
                            if (overflow != 0 || rawInt < std::numeric_limits<int>::min()
                                || rawInt > std::numeric_limits<int>::max())
                            {
                                throw std::invalid_argument(
                                    "extra_channel_args integer value for '" + key + "' overflows 32-bit int");
                            }
                            if (rawInt == -1 && PyErr_Occurred())
                            {
                                throw nb::python_error();
                            }
                            parsedArgs.emplace_back(std::move(key), static_cast<int>(rawInt));
                        }
                        else if (PyUnicode_Check(valPtr))
                        {
                            Py_ssize_t valLen = 0;
                            char const* valChars = PyUnicode_AsUTF8AndSize(valPtr, &valLen);
                            if (valChars == nullptr)
                            {
                                throw nb::python_error();
                            }
                            parsedArgs.emplace_back(std::move(key), std::string(valChars, static_cast<size_t>(valLen)));
                        }
                        else
                        {
                            throw std::invalid_argument(
                                "extra_channel_args value for '" + key + "' must be int or str");
                        }
                    }
                }
                new (self) NativeEngineGrpcServer(
                    bindAddress, maxReceiveMessageBytes, coreAffinity, maxSendMessageBytes, parsedArgs);
            },
            nb::arg("bind_address"), nb::arg("max_message_bytes") = kMaxGrpcMessageBytes,
            nb::arg("core_affinity") = std::string(), nb::arg("max_send_message_bytes") = -1,
            nb::arg("extra_channel_args") = nb::none())
        .def_prop_ro("port", &NativeEngineGrpcServer::port)
        .def_prop_ro("coalesced_frame_count", &NativeEngineGrpcServer::coalescedFrameCount)
        .def("_session_stats_for_test", &NativeEngineGrpcServer::sessionStatsForTest, nb::arg("stream_id"))
        .def("_load_snapshot_meta_for_test", &NativeEngineGrpcServer::loadSnapshotMetaForTest)
        .def("_age_load_snapshot_for_test", &NativeEngineGrpcServer::ageLoadSnapshotForTest, nb::arg("age_ns"))
        .def("_set_server_stream_max_outbox_bytes_for_test",
            &NativeEngineGrpcServer::setServerStreamMaxOutboxBytesForTest, nb::arg("max_bytes"))
        .def("set_health_state", &NativeEngineGrpcServer::setHealthState, nb::arg("health_state"),
            nb::arg("message") = std::string(), nb::arg("transfer_backend") = std::string(),
            nb::arg("active_handoffs") = 0U, nb::arg("executor_ok") = nb::none())
        .def("set_load_snapshot", &NativeEngineGrpcServer::setLoadSnapshot, nb::arg("data"),
            nb::arg("refresh_timestamp") = true)
        .def("configure_session", &NativeEngineGrpcServer::configureSession, nb::arg("stream_id"),
            nb::arg("max_rows_per_frame"), nb::arg("max_frame_bytes"), nb::arg("merge_unconsumed_frames"),
            nb::arg("merge_unconsumed_bytes"), nb::arg("hard_unconsumed_bytes"), nb::arg("stall_timeout_ms"))
        .def("take_session_events", &NativeEngineGrpcServer::takeSessionEvents, nb::arg("timeout") = nb::none())
        .def("take_control_events", &NativeEngineGrpcServer::takeControlEvents, nb::arg("timeout") = nb::none())
        .def("send_session_message", &NativeEngineGrpcServer::sendSessionMessage, nb::arg("stream_id"), nb::arg("data"),
            nb::arg("is_frame") = false, nb::arg("is_notice_barrier") = false, nb::arg("is_engine_dead") = false)
        .def("finish_session", &NativeEngineGrpcServer::finishSession, nb::arg("stream_id"), nb::arg("grpc_code") = 0,
            nb::arg("message") = std::string())
        .def("drain_unsent_session_messages", &NativeEngineGrpcServer::drainUnsentSessionMessages, nb::arg("stream_id"))
        .def("reply_unary", &NativeEngineGrpcServer::replyUnary, nb::arg("call_id"), nb::arg("data"))
        .def("fail_call", &NativeEngineGrpcServer::failCall, nb::arg("call_id"), nb::arg("grpc_code"),
            nb::arg("message"))
        .def("send_server_stream", &NativeEngineGrpcServer::sendServerStream, nb::arg("call_id"), nb::arg("data"))
        .def("finish_server_stream", &NativeEngineGrpcServer::finishServerStream, nb::arg("call_id"),
            nb::arg("grpc_code") = 0, nb::arg("message") = std::string())
        .def("stop", &NativeEngineGrpcServer::stop, nb::arg("grace_seconds") = 5.0,
            nb::call_guard<nb::gil_scoped_release>());
}

} // namespace tensorrt_llm::nanobind::engine_service

#if defined(TRTLLM_ENGINE_SERVICE_STANDALONE)
NB_MODULE(_engine_service_native, m)
{
    m.doc() = "Standalone nanobind C++ gRPC Callback server for trtllm.engine.v1";
    tensorrt_llm::nanobind::engine_service::initBindings(m);
}
#endif // defined(TRTLLM_ENGINE_SERVICE_STANDALONE)
