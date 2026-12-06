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

#include <grpc/slice.h>
#include <grpcpp/generic/callback_generic_service.h>
#include <grpcpp/security/server_credentials.h>
#include <grpcpp/server.h>
#include <grpcpp/server_builder.h>
#include <grpcpp/support/byte_buffer.h>
#include <grpcpp/support/slice.h>
#include <grpcpp/support/status.h>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#if !defined(_WIN32)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#include <algorithm>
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

// Event kinds delivered to Python intake threads.
enum EventKind : int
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
};

// ---------------------------------------------------------------------------
// Utility helpers (no GIL, pure C++)
// ---------------------------------------------------------------------------

std::string toString(ByteBuffer const& buffer)
{
    std::string out;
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
#endif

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
#endif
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
        result |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0)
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

bool peekFrameSeqWire(std::string_view serialized, uint64_t* outSeq)
{
    auto const* data = reinterpret_cast<uint8_t const*>(serialized.data());
    size_t const size = serialized.size();
    size_t pos = 0;
    while (pos < size)
    {
        uint64_t tag = 0;
        if (!readVarint(data, size, &pos, &tag))
        {
            return false;
        }
        uint32_t const fieldNum = static_cast<uint32_t>(tag >> 3);
        uint32_t const wireType = static_cast<uint32_t>(tag & 0x7u);
        if (fieldNum == 2 && wireType == 2)
        {
            uint64_t frameLen = 0;
            if (!readVarint(data, size, &pos, &frameLen) || frameLen > static_cast<uint64_t>(size - pos))
            {
                return false;
            }
            size_t const frameEnd = pos + static_cast<size_t>(frameLen);
            size_t fpos = pos;
            uint64_t seq = 0;
            while (fpos < frameEnd)
            {
                uint64_t ftag = 0;
                if (!readVarint(data, frameEnd, &fpos, &ftag))
                {
                    return false;
                }
                uint32_t const fFieldNum = static_cast<uint32_t>(ftag >> 3);
                uint32_t const fWireType = static_cast<uint32_t>(ftag & 0x7u);
                if (fFieldNum == 1 && fWireType == 0)
                {
                    if (!readVarint(data, frameEnd, &fpos, &seq))
                    {
                        return false;
                    }
                    *outSeq = seq;
                    return true;
                }
                if (!skipProtoField(data, frameEnd, &fpos, fWireType))
                {
                    return false;
                }
            }
            *outSeq = seq;
            return true;
        }
        if (!skipProtoField(data, size, &pos, wireType))
        {
            return false;
        }
    }
    return false;
}

uint32_t readU32LE(char const* p)
{
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void appendU32LE(std::string& dst, uint32_t v)
{
    char buf[4];
    std::memcpy(buf, &v, sizeof(v));
    dst.append(buf, 4);
}

// Append a Frame's CSR offset column (u32[N+1]) onto dst (u32[M+1]).
void appendCsrOffsets(std::string& dst, std::string const& src)
{
    if (src.size() < 4)
    {
        return;
    }
    if (dst.empty())
    {
        dst = src;
        return;
    }
    uint32_t base = readU32LE(dst.data() + dst.size() - 4);
    uint32_t src0 = readU32LE(src.data());
    size_t count = src.size() / 4;
    dst.reserve(dst.size() + (count - 1) * 4);
    for (size_t i = 1; i < count; ++i)
    {
        uint32_t v = readU32LE(src.data() + i * 4);
        appendU32LE(dst, base + (v - src0));
    }
}

void padZeroBytes(std::string& dst, size_t nBytes)
{
    if (nBytes > 0)
    {
        dst.append(nBytes, '\0');
    }
}

void padRepeatU32(std::string& dst, size_t count, uint32_t val)
{
    dst.reserve(dst.size() + count * 4);
    for (size_t i = 0; i < count; ++i)
    {
        appendU32LE(dst, val);
    }
}

void padRepeatU64(std::string& dst, size_t count, uint64_t val)
{
    dst.reserve(dst.size() + count * 8);
    char buf[8];
    std::memcpy(buf, &val, sizeof(val));
    for (size_t i = 0; i < count; ++i)
    {
        dst.append(buf, 8);
    }
}

// Coalesce `src` Frame into `dst` Frame (strictly preserving CSR offsets, optional columns,
// extra_index remapping, logprobs presence alignment, and piggybacked acks/stats/lora).
// Returns false if merging would exceed row or byte limits.
bool coalesceFrameInto(pb::Frame& dst, pb::Frame const& src, uint32_t maxRows, uint32_t maxBytes)
{
    uint32_t const n1 = dst.n_rows();
    uint32_t const n2 = src.n_rows();
    uint64_t const totalRows = static_cast<uint64_t>(n1) + static_cast<uint64_t>(n2);
    if (totalRows > std::numeric_limits<uint32_t>::max())
    {
        return false;
    }
    if (maxRows > 0 && totalRows > static_cast<uint64_t>(maxRows))
    {
        return false;
    }

    uint32_t const t1 = static_cast<uint32_t>(dst.tokens().size() / 4);
    uint32_t const t2 = static_cast<uint32_t>(src.tokens().size() / 4);

    if (maxBytes > 0)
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
        constexpr size_t kProtobufFramingMargin = 128;
        size_t const estBytes = dst.ByteSizeLong() + src.ByteSizeLong() + padBytes + kProtobufFramingMargin;
        if (estBytes > maxBytes)
        {
            return false;
        }
    }

    // Header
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
    dst.set_n_rows(n1 + n2);

    // Required hot columns
    dst.mutable_handle()->append(src.handle());
    dst.mutable_finish()->append(src.finish());
    dst.mutable_row_flags()->append(src.row_flags());
    appendCsrOffsets(*dst.mutable_token_offsets(), src.token_offsets());
    dst.mutable_tokens()->append(src.tokens());

    // Optional per-row columns: materialize default values on whichever side omitted them.
    auto mergeOptionalRowCol = [n1, n2](std::string* d, std::string const& s, size_t elemBytes, uint64_t defaultVal)
    {
        if (d->empty() && s.empty())
        {
            return;
        }
        if (d->empty())
        {
            if (elemBytes == 4 && defaultVal != 0)
            {
                padRepeatU32(*d, n1, static_cast<uint32_t>(defaultVal));
            }
            else if (elemBytes == 8 && defaultVal != 0)
            {
                padRepeatU64(*d, n1, defaultVal);
            }
            else
            {
                padZeroBytes(*d, static_cast<size_t>(n1) * elemBytes);
            }
        }
        if (s.empty())
        {
            if (elemBytes == 4 && defaultVal != 0)
            {
                padRepeatU32(*d, n2, static_cast<uint32_t>(defaultVal));
            }
            else if (elemBytes == 8 && defaultVal != 0)
            {
                padRepeatU64(*d, n2, defaultVal);
            }
            else
            {
                padZeroBytes(*d, static_cast<size_t>(n2) * elemBytes);
            }
        }
        else
        {
            d->append(s);
        }
    };

    uint32_t negOneU32 = 0xFFFFFFFFu;
    double const nanD = std::numeric_limits<double>::quiet_NaN();
    uint64_t nanDBits = 0;
    std::memcpy(&nanDBits, &nanD, sizeof(nanDBits));
    mergeOptionalRowCol(dst.mutable_seq(), src.seq(), 4, 0u);
    mergeOptionalRowCol(dst.mutable_stop_index(), src.stop_index(), 4, negOneU32);
    mergeOptionalRowCol(dst.mutable_replace_from(), src.replace_from(), 4, negOneU32);
    mergeOptionalRowCol(dst.mutable_cum_logprob(), src.cum_logprob(), 8, nanDBits);
    mergeOptionalRowCol(dst.mutable_decoding_iter(), src.decoding_iter(), 4, 0u);
    mergeOptionalRowCol(dst.mutable_cached_tokens(), src.cached_tokens(), 4, 0u);
    float const nanF = std::numeric_limits<float>::quiet_NaN();
    uint32_t nanFBits = 0;
    std::memcpy(&nanFBits, &nanF, sizeof(nanFBits));
    mergeOptionalRowCol(dst.mutable_avg_decoded_tokens_per_iter(), src.avg_decoded_tokens_per_iter(), 4, nanFBits);

    // extra_index + extras[] remapping
    uint32_t const baseExtra = static_cast<uint32_t>(dst.extras_size());
    if (!dst.extra_index().empty() || !src.extra_index().empty() || src.extras_size() > 0)
    {
        if (dst.extra_index().empty())
        {
            padRepeatU32(*dst.mutable_extra_index(), n1, negOneU32);
        }
        if (src.extra_index().empty())
        {
            padRepeatU32(*dst.mutable_extra_index(), n2, negOneU32);
        }
        else
        {
            auto* dIdx = dst.mutable_extra_index();
            dIdx->reserve(dIdx->size() + src.extra_index().size());
            size_t count = src.extra_index().size() / 4;
            for (size_t i = 0; i < count; ++i)
            {
                uint32_t v = readU32LE(src.extra_index().data() + i * 4);
                appendU32LE(*dIdx, (v == negOneU32) ? negOneU32 : (v + baseExtra));
            }
        }
        for (auto const& ex : src.extras())
        {
            *dst.add_extras() = ex;
        }
    }

    // Optional per-token logprobs columns
    bool hasLp = !dst.lp_sampled().empty() || !src.lp_sampled().empty();
    if (hasLp)
    {
        float nanVal = std::numeric_limits<float>::quiet_NaN();
        uint32_t nanBits = 0;
        std::memcpy(&nanBits, &nanVal, 4);
        if (dst.lp_sampled().empty() && t1 > 0)
        {
            padRepeatU32(*dst.mutable_lp_sampled(), t1, nanBits);
        }
        if (src.lp_sampled().empty() && t2 > 0)
        {
            padRepeatU32(*dst.mutable_lp_sampled(), t2, nanBits);
        }
        else
        {
            dst.mutable_lp_sampled()->append(src.lp_sampled());
        }
    }

    bool hasRank = !dst.lp_rank().empty() || !src.lp_rank().empty();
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

    bool hasTopk = !dst.lp_topk_offsets().empty() || !src.lp_topk_offsets().empty();
    if (hasTopk)
    {
        if (dst.lp_topk_offsets().empty())
        {
            padZeroBytes(*dst.mutable_lp_topk_offsets(), static_cast<size_t>(t1 + 1) * 4);
        }
        if (src.lp_topk_offsets().empty())
        {
            uint32_t tail = readU32LE(dst.lp_topk_offsets().data() + dst.lp_topk_offsets().size() - 4);
            padRepeatU32(*dst.mutable_lp_topk_offsets(), t2, tail);
        }
        else
        {
            appendCsrOffsets(*dst.mutable_lp_topk_offsets(), src.lp_topk_offsets());
            dst.mutable_lp_topk_ids()->append(src.lp_topk_ids());
            dst.mutable_lp_topk_logprobs()->append(src.lp_topk_logprobs());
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
    int kind = 0;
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

struct SessionSlot
{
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
    uint64_t stallSinceNs = 0;

    bool closing = false;
    bool finishWithStatus = false;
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

    // Reactors whose StartRead() was paused due to inbound event queue backpressure (SEC-01).
    // Resumed in takeSessionEvents() / takeControlEvents() once queues drain below low-water mark.
    std::vector<SessionReactor*> pausedSessionReaders;
    std::vector<ClientStreamReactor*> pausedClientStreamReaders;

    std::unordered_map<uint64_t, std::shared_ptr<SessionSlot>> sessions;
    std::unordered_map<uint64_t, UnaryCallReactor*> unaryCalls;
    std::unordered_map<uint64_t, ServerStreamReactor*> serverStreams;
    std::unordered_map<uint64_t, ClientStreamReactor*> clientStreams;
    std::vector<HealthWatchReactor*> healthWatchers;

    uint64_t nextId = 1;
    std::atomic<bool> stopped{false};

    // Fast-path C++ snapshots (Guardrail #3: Health / GetLoad answered without Python GIL)
    int healthState = static_cast<int>(pb::HEALTH_STATE_STARTING);
    bool healthExecutorOk = true;
    std::string healthMessage;
    std::string healthTransferBackend;
    uint32_t activeHandoffs = 0;
    std::string cachedLoadBytes; // serialized pb::LoadInfo (optional; empty -> delegate to Python)
    uint64_t cachedLoadUpdatedSteadyNs = 0;

    std::string grpcCoreAffinity;
    std::atomic<uint64_t> coalescedFrameCount{0};
};

static void pushSessionEventLocked(SharedState& state, EventItem&& ev)
{
    state.sessionEventsBytes += ev.payload.size();
    state.sessionEvents.push_back(std::move(ev));
}

static void pushControlEventLocked(SharedState& state, EventItem&& ev)
{
    state.controlEventsBytes += ev.payload.size();
    state.controlEvents.push_back(std::move(ev));
}

static bool isSessionQueueBackpressuredLocked(SharedState const& state)
{
    return state.sessionEvents.size() >= kMaxInboundEvents || state.sessionEventsBytes >= kMaxInboundBytes;
}

static bool isControlQueueBackpressuredLocked(SharedState const& state)
{
    return state.controlEvents.size() >= kMaxInboundEvents || state.controlEventsBytes >= kMaxInboundBytes;
}

// RAII hold guard keeping a refcounted reactor alive across a gRPC callback or external call
// so synchronous OnDone() -> removeHold() cannot delete the reactor while caller code still runs.
template <typename ReactorT>
class ReactorHoldGuard
{
public:
    explicit ReactorHoldGuard(ReactorT* r) noexcept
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
    ReactorT* mReactor;
};

static void stashUnsentOutboxLocked(SessionSlot& slot)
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

static bool emitSessionUnsentEventsLocked(SharedState& state, SessionSlot& slot)
{
    stashUnsentOutboxLocked(slot);
    if (slot.unsentMessages.empty())
    {
        return false;
    }
    for (auto& msg : slot.unsentMessages)
    {
        EventItem ev;
        ev.kind = kSessionUnsentFrame;
        ev.id = slot.streamId;
        ev.payload = std::move(msg);
        pushSessionEventLocked(state, std::move(ev));
    }
    slot.unsentMessages.clear();
    return true;
}

// ---------------------------------------------------------------------------
// Fast-path Health Watch Reactor (grpc.health.v1.Health/Watch, zero GIL)
// ---------------------------------------------------------------------------

class HealthWatchReactor final : public grpc::ServerGenericBidiReactor
{
public:
    explicit HealthWatchReactor(std::shared_ptr<SharedState> state)
        : mState(std::move(state))
    {
        ReactorHoldGuard guard(this);
        StartRead(&mReqBuf);
    }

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

    void OnReadDone(bool ok) override
    {
        ReactorHoldGuard guard(this);
        if (!ok)
        {
            bool finishNow = false;
            Status finishSt = Status::OK;
            {
                std::lock_guard lock(mState->mutex);
                mReading = false;
                if (!mFinished)
                {
                    mFinished = true;
                    finishNow = true;
                    finishSt = mCancelled ? Status(StatusCode::CANCELLED, "watch cancelled") : Status::OK;
                }
            }
            if (finishNow)
            {
                Finish(finishSt);
            }
            return;
        }
        hpb::HealthCheckRequest req;
        if (!req.ParseFromString(toString(mReqBuf)))
        {
            bool finishNow = false;
            Status finishSt = Status(StatusCode::INVALID_ARGUMENT, "invalid HealthCheckRequest");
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
                mWriteBuf = toBuffer(resp.SerializeAsString());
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
    void prepareWriteLocked()
    {
        hpb::HealthCheckResponse resp;
        resp.set_status(mPendingStatus);
        mLastSent = mPendingStatus;
        mHasPending = false;
        mWriteBuf = toBuffer(resp.SerializeAsString());
        mWriting = true;
    }

    std::shared_ptr<SharedState> mState;
    ByteBuffer mReqBuf;
    ByteBuffer mWriteBuf;
    std::string mService;
    hpb::HealthCheckResponse::ServingStatus mLastSent = hpb::HealthCheckResponse::UNKNOWN;
    hpb::HealthCheckResponse::ServingStatus mPendingStatus = hpb::HealthCheckResponse::UNKNOWN;
    std::atomic<uint32_t> mHolds{1};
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

class ImmediateUnaryReactor final : public grpc::ServerGenericBidiReactor
{
public:
    ImmediateUnaryReactor(
        std::shared_ptr<SharedState> state, std::function<Status(std::string const&, std::string*)> fn)
        : mState(std::move(state))
        , mHandler(std::move(fn))
    {
        ReactorHoldGuard hold(this);
        StartRead(&mReqBuf);
    }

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

    void OnReadDone(bool ok) override
    {
        ReactorHoldGuard hold(this);
        if (!ok)
        {
            Finish(Status(StatusCode::CANCELLED, "request read failed"));
            return;
        }
        std::string respBytes;
        Status st = mHandler(toString(mReqBuf), &respBytes);
        if (!st.ok())
        {
            Finish(st);
            return;
        }
        mRespBuf = toBuffer(respBytes);
        StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
    }

    void OnDone() override
    {
        removeHold();
    }

private:
    std::shared_ptr<SharedState> mState;
    std::function<Status(std::string const&, std::string*)> mHandler;
    std::atomic<uint32_t> mHolds{1};
    ByteBuffer mReqBuf;
    ByteBuffer mRespBuf;
};

// ---------------------------------------------------------------------------
// SessionService.Stream Bidi Reactor (with C++ coalescing + backpressure)
// ---------------------------------------------------------------------------

class SessionReactor final : public grpc::ServerGenericBidiReactor
{
public:
    SessionReactor(std::shared_ptr<SharedState> state, grpc::CallbackServerContext* ctx)
        : mState(std::move(state))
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
                mStreamId = mState->nextId++;
                mSlot = std::make_shared<SessionSlot>();
                mSlot->streamId = mStreamId;
                mSlot->reactor = this;
                mState->sessions[mStreamId] = mSlot;
                mReading = true;
                ++mReadLaunchDepth;
                addHold();

                EventItem ev;
                ev.kind = kSessionOpened;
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

    // External callers holding mState->mutex must call addHold() before releasing the lock
    // and pair it with removeHold() after startPreparedWrite()/finishNow() returns so OnDone()
    // cannot delete this reactor mid-call.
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

    // Resume a StartRead() previously paused by inbound queue backpressure.
    // Must be called WITHOUT mState->mutex held after takeSessionEvents() claimed this reactor
    // with addHold() and incremented mReadLaunchDepth.
    void resumePausedRead()
    {
        StartRead(&mReadBuf);
        completeReadLaunch();
        removeHold();
    }

    // Must be called WITH mState->mutex held. Claims a paused read for resumption outside lock.
    bool claimPausedReadLocked()
    {
        if (!mReadPaused || mReading || mReadEof || mFinished || mCancelled || mPendingFinish
            || mState->stopped.load(std::memory_order_relaxed) || (mSlot && mSlot->closing))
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

    // Safely invoke TryCancel() on the gRPC ServerContext to unwind a flow-control-stalled
    // StartWrite() (must only be called while holding a ReactorHoldGuard / mHolds, and before
    // OnDone() clears mCtxAlive).
    void tryCancelContext()
    {
        grpc::CallbackServerContext* ctx = nullptr;
        {
            std::lock_guard lock(mState->mutex);
            if (mCtxAlive && mCtx != nullptr)
            {
                ctx = mCtx;
            }
        }
        if (ctx != nullptr)
        {
            ctx->TryCancel();
        }
    }

    void OnReadDone(bool ok) override
    {
        ReactorHoldGuard guard(this);
        bool finishNow = false;
        Status finishSt = Status::OK;
        bool readAgain = false;

        if (!ok)
        {
            bool notifySession = false;
            {
                std::lock_guard lock(mState->mutex);
                mReading = false;
                mReadEof = true;
                if (mFinished)
                {
                    return;
                }
                if (!mCancelled)
                {
                    EventItem ev;
                    ev.kind = kSessionClientEof;
                    ev.id = mStreamId;
                    pushSessionEventLocked(*mState, std::move(ev));
                    notifySession = true;
                }
                if (mCancelled)
                {
                    requestPendingFinishLocked(mSlot && mSlot->finishWithStatus
                            ? mSlot->finishStatus
                            : Status(StatusCode::CANCELLED, "session cancelled"));
                }
                else if (mSlot && mSlot->finishWithStatus && mSlot->outbox.empty())
                {
                    requestPendingFinishLocked(mSlot->finishStatus);
                }
                else if (mState->stopped.load(std::memory_order_relaxed))
                {
                    requestPendingFinishLocked(Status(StatusCode::UNAVAILABLE, "server stopped"));
                }
                tryClaimDeferredFinishLocked(&finishNow, &finishSt);
            }
            if (notifySession)
            {
                mState->eventCv.notify_one();
            }
            if (finishNow)
            {
                Finish(finishSt);
            }
            return;
        }

        std::string raw = toString(mReadBuf);
        // Peek consumed_frame_seq without touching Python so C++ backpressure stays accurate in real time.
        uint64_t progressSeq = 0;
        {
            pb::ClientMessage msg;
            if (msg.ParseFromString(raw))
            {
                switch (msg.payload_case())
                {
                case pb::ClientMessage::kSubmitBatch: progressSeq = msg.submit_batch().consumed_frame_seq(); break;
                case pb::ClientMessage::kCancelBatch: progressSeq = msg.cancel_batch().consumed_frame_seq(); break;
                case pb::ClientMessage::kProgress: progressSeq = msg.progress().consumed_frame_seq(); break;
                default: break;
                }
            }
        }

        bool notifySession = false;
        {
            std::lock_guard lock(mState->mutex);
            mReading = false;
            if (mSlot && progressSeq > 0)
            {
                advanceProgressLocked(*mSlot, progressSeq);
            }
            if (mFinished)
            {
                return;
            }
            if (mCancelled || mPendingFinish || mState->stopped.load(std::memory_order_relaxed)
                || (mSlot && mSlot->closing))
            {
                if (mCancelled)
                {
                    requestPendingFinishLocked(mSlot && mSlot->finishWithStatus
                            ? mSlot->finishStatus
                            : Status(StatusCode::CANCELLED, "session cancelled"));
                }
                else if (mSlot && mSlot->finishWithStatus && mSlot->outbox.empty())
                {
                    requestPendingFinishLocked(mSlot->finishStatus);
                }
                else if (mState->stopped.load(std::memory_order_relaxed))
                {
                    requestPendingFinishLocked(Status(StatusCode::UNAVAILABLE, "server stopped"));
                }
                tryClaimDeferredFinishLocked(&finishNow, &finishSt);
            }
            else
            {
                EventItem ev;
                ev.kind = kSessionMessage;
                ev.id = mStreamId;
                ev.payload = std::move(raw);
                pushSessionEventLocked(*mState, std::move(ev));
                notifySession = true;
                if (isSessionQueueBackpressuredLocked(*mState))
                {
                    // Pause StartRead() to exert HTTP/2 flow-control backpressure until Python
                    // drains sessionEvents below low-water mark in takeSessionEvents().
                    if (!mReadPaused)
                    {
                        mReadPaused = true;
                        mState->pausedSessionReaders.push_back(this);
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
        if (notifySession)
        {
            mState->eventCv.notify_one();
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

    // Must be called WITH mState->mutex held. Evaluates slow-consumer hard byte ceiling and stall
    // timeout even while mWriting == true (when HTTP/2 flow control stalls StartWrite). Returns true
    // if slow-consumer abort was triggered on this call (setting *doCancelCtx when a write is in
    // flight so the caller can invoke TryCancel() after releasing the lock).
    bool enforceSlowConsumerLocked(bool* doCancelCtx, bool* notifySession)
    {
        if (mFinished || !mSlot || mSlot->finishWithStatus)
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
        if (!mCancelEventEmitted)
        {
            mCancelEventEmitted = true;
            EventItem ev;
            ev.kind = kSessionCancelled;
            ev.id = mStreamId;
            pushSessionEventLocked(*mState, std::move(ev));
            *notifySession = true;
        }
        if (mWriting && mCtxAlive && mCtx != nullptr)
        {
            *doCancelCtx = true;
        }
        return true;
    }

    // Must be called WITH mState->mutex held. Allows an explicit non-OK status from finishSession()
    // to upgrade an already-latched OK or generic CANCELLED pending finish status before Finish(),
    // and requests TryCancel() when a write is stalled in flight so Finish() can actually run.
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
        if (doCancelCtx != nullptr && !status.ok() && mWriting && mCtxAlive && mCtx != nullptr)
        {
            *doCancelCtx = true;
        }
    }

    // Must be called WITH mState->mutex held. Claims mWriting or mFinished atomically inside the
    // caller's critical section so OnCancel/OnWriteDone cannot Finish before the caller executes
    // startPreparedWrite() or finishNow() after releasing the lock.
    // Note: if coalescing is needed, pops the frames to merge into *coalesceBatch and marks
    // mWriting = true so the caller can perform protobuf ParseFromString/coalesceFrameInto/
    // SerializeAsString OUTSIDE mState->mutex, then call commitCoalescedWriteAndStart().
    struct CoalesceBatch
    {
        std::vector<OutboundSessionMsg> items;
        uint32_t maxRowsPerFrame = 1024;
        uint32_t maxFrameBytes = 16 * 1024 * 1024;
        uint64_t emittedFrameSeqSnapshot = 0;
    };

    void prepareNextForExternalLocked(bool* doWrite, bool* doFinish, Status* finishSt, bool* doCancelCtx = nullptr,
        bool* notifySession = nullptr, CoalesceBatch* coalesceBatch = nullptr)
    {
        prepareNextLocked(doWrite, doFinish, finishSt, doCancelCtx, notifySession, coalesceBatch);
    }

    void startPreparedWrite()
    {
        StartWrite(&mWriteBuf);
    }

    // Executes deferred frame coalescing OUTSIDE mState->mutex, commits the resulting frame to
    // slot accounting under mState->mutex, and kicks off StartWrite(&mWriteBuf).
    // Caller must hold a ReactorHoldGuard / addHold() until this returns.
    void runCoalescedWrite(CoalesceBatch&& batch)
    {
        if (batch.items.empty())
        {
            return;
        }
        OutboundSessionMsg item = std::move(batch.items.front());
        std::vector<OutboundSessionMsg> unmerged;
        uint64_t mergedCount = 0;

        pb::ServerMessage baseMsg;
        if (baseMsg.ParseFromString(item.serialized) && baseMsg.has_frame())
        {
            // Intentionally keep maxSeq (not contiguous renumbering): Python's _SessionState tracks
            // unacked_frames using its assigned frame_seq, so preserving maxSeq ensures client
            // consumed_frame_seq drains every absorbed frame cleanly in both C++ and Python.
            uint64_t maxSeq = baseMsg.frame().frame_seq();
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
            for (; idx < batch.items.size(); ++idx)
            {
                unmerged.push_back(std::move(batch.items[idx]));
            }
            uint64_t seq = (maxSeq > 0) ? maxSeq : (batch.emittedFrameSeqSnapshot + 1);
            if (mergedCount > 0)
            {
                mState->coalescedFrameCount.fetch_add(mergedCount, std::memory_order_relaxed);
                baseMsg.mutable_frame()->set_frame_seq(seq);
                item.serialized = baseMsg.SerializeAsString();
                item.byteSize = item.serialized.size();
            }
            else if (baseMsg.frame().frame_seq() != seq)
            {
                baseMsg.mutable_frame()->set_frame_seq(seq);
                item.serialized = baseMsg.SerializeAsString();
                item.byteSize = item.serialized.size();
            }
            item.frameSeq = seq;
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
            std::lock_guard lock(mState->mutex);
            // Put any unmerged frames back at the front of the outbox in original order.
            if (mSlot && !unmerged.empty())
            {
                for (auto it = unmerged.rbegin(); it != unmerged.rend(); ++it)
                {
                    mSlot->outboxBytes += it->byteSize;
                    mSlot->outbox.push_front(std::move(*it));
                }
            }
            if (mFinished || mCancelled || (mSlot && mSlot->finishWithStatus && !mSlot->finishStatus.ok()))
            {
                mWriting = false;
                if (mSlot && item.isFrame && !item.serialized.empty())
                {
                    mSlot->unsentMessages.push_back(std::move(item.serialized));
                }
                if (mSlot)
                {
                    stashUnsentOutboxLocked(*mSlot);
                }
                if (!mPendingFinish && !mFinished)
                {
                    requestPendingFinishLocked(mSlot && mSlot->finishWithStatus
                            ? mSlot->finishStatus
                            : Status(StatusCode::CANCELLED, "session cancelled"));
                }
                tryClaimDeferredFinishLocked(&doFinish, &finishSt);
            }
            else
            {
                if (mSlot && item.isFrame && item.frameSeq > 0)
                {
                    mSlot->emittedFrameSeq = std::max(mSlot->emittedFrameSeq, item.frameSeq);
                    mSlot->unackedFrames.emplace_back(item.frameSeq, item.byteSize);
                    mSlot->unackedBytes += item.byteSize;
                    updateStallTimerLocked(*mSlot, steadyNowNs());
                }
                mLastWriteWasEngineDead = item.isEngineDead;
                mInflightWriteIsFrame = item.isFrame;
                if (item.isFrame)
                {
                    mInflightWriteSerialized = item.serialized;
                }
                else
                {
                    mInflightWriteSerialized.clear();
                }
                mWriteBuf = toBuffer(item.serialized);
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
        bool doWrite = false;
        bool doFinish = false;
        bool doCancelCtx = false;
        bool notifyCancelled = false;
        Status finishSt = Status::OK;
        CoalesceBatch coalesceBatch;
        {
            std::lock_guard lock(mState->mutex);
            mWriting = false;
            if (!ok)
            {
                if (mSlot && mInflightWriteIsFrame && !mInflightWriteSerialized.empty())
                {
                    mSlot->unsentMessages.push_back(std::move(mInflightWriteSerialized));
                }
                mInflightWriteSerialized.clear();
                mInflightWriteIsFrame = false;
                if (mSlot)
                {
                    mSlot->closing = true;
                    if (!mSlot->finishWithStatus || mSlot->finishStatus.error_code() == StatusCode::OK)
                    {
                        mSlot->finishWithStatus = true;
                        mSlot->finishStatus = Status(StatusCode::CANCELLED, "write failed");
                    }
                    stashUnsentOutboxLocked(*mSlot);
                }
                mCancelled = true;
                if (!mCancelEventEmitted)
                {
                    mCancelEventEmitted = true;
                    EventItem ev;
                    ev.kind = kSessionCancelled;
                    ev.id = mStreamId;
                    pushSessionEventLocked(*mState, std::move(ev));
                    notifyCancelled = true;
                }
                requestPendingFinishLocked(mSlot && mSlot->finishWithStatus
                        ? mSlot->finishStatus
                        : Status(StatusCode::CANCELLED, "write failed"));
                tryClaimDeferredFinishLocked(&doFinish, &finishSt);
            }
            else if (mLastWriteWasEngineDead)
            {
                mInflightWriteSerialized.clear();
                mInflightWriteIsFrame = false;
                if (mSlot)
                {
                    mSlot->closing = true;
                }
                requestPendingFinishLocked(Status::OK);
                tryClaimDeferredFinishLocked(&doFinish, &finishSt);
            }
            else
            {
                mInflightWriteSerialized.clear();
                mInflightWriteIsFrame = false;
                prepareNextLocked(&doWrite, &doFinish, &finishSt, &doCancelCtx, &notifyCancelled, &coalesceBatch);
            }
        }
        if (notifyCancelled)
        {
            mState->eventCv.notify_one();
        }
        if (doCancelCtx)
        {
            tryCancelContext();
        }
        if (!coalesceBatch.items.empty())
        {
            runCoalescedWrite(std::move(coalesceBatch));
        }
        else if (doWrite)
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
        bool notifyCancelled = false;
        Status finishSt(StatusCode::CANCELLED, "session cancelled");
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            if (mSlot)
            {
                mSlot->closing = true;
                if (!mSlot->finishWithStatus || mSlot->finishStatus.error_code() == StatusCode::OK)
                {
                    mSlot->finishWithStatus = true;
                    mSlot->finishStatus = finishSt;
                }
                stashUnsentOutboxLocked(*mSlot);
            }
            if (!mCancelEventEmitted)
            {
                mCancelEventEmitted = true;
                EventItem ev;
                ev.kind = kSessionCancelled;
                ev.id = mStreamId;
                pushSessionEventLocked(*mState, std::move(ev));
                notifyCancelled = true;
            }
            if (!mReading && !mFinished)
            {
                requestPendingFinishLocked(mSlot && mSlot->finishWithStatus ? mSlot->finishStatus : finishSt);
                tryClaimDeferredFinishLocked(&doFinish, &finishSt);
            }
        }
        if (notifyCancelled)
        {
            mState->eventCv.notify_one();
        }
        if (doFinish)
        {
            Finish(finishSt);
        }
    }

    void OnDone() override
    {
        bool notifySession = false;
        {
            std::lock_guard lock(mState->mutex);
            mCtxAlive = false;
            mCtx = nullptr;
            if (mReadPaused)
            {
                mReadPaused = false;
                auto& vec = mState->pausedSessionReaders;
                vec.erase(std::remove(vec.begin(), vec.end(), this), vec.end());
            }
            if (mSlot)
            {
                mSlot->reactor = nullptr;
                mSlot->detached = true;
                if (mInflightWriteIsFrame && !mInflightWriteSerialized.empty())
                {
                    mSlot->unsentMessages.push_back(std::move(mInflightWriteSerialized));
                    mInflightWriteSerialized.clear();
                    mInflightWriteIsFrame = false;
                }
                if (emitSessionUnsentEventsLocked(*mState, *mSlot))
                {
                    notifySession = true;
                }
                if (!mCancelEventEmitted)
                {
                    mCancelEventEmitted = true;
                    EventItem ev;
                    ev.kind = kSessionCancelled;
                    ev.id = mStreamId;
                    pushSessionEventLocked(*mState, std::move(ev));
                    notifySession = true;
                }
            }
            mState->sessions.erase(mStreamId);
        }
        if (notifySession)
        {
            mState->eventCv.notify_one();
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
        size_t unconsumedBytes = slot.outboxBytes + slot.unackedBytes;
        bool shouldTick = (slot.emittedFrameSeq > slot.consumedFrameSeq)
            && (!slot.outbox.empty() || (slot.mergeUnconsumedBytes > 0 && unconsumedBytes > slot.mergeUnconsumedBytes));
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
        size_t unconsumedBytes = slot.outboxBytes + slot.unackedBytes;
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
        if (!mFinished && mPendingFinish && !mWriting && mReadLaunchDepth == 0)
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
            std::lock_guard lock(mState->mutex);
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

    void prepareNextLocked(bool* doWrite, bool* doFinish, Status* finishSt, bool* doCancelCtx = nullptr,
        bool* notifySession = nullptr, CoalesceBatch* coalesceBatch = nullptr)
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
            // stalled in flight (NATIVE-03); cancelling the context unwinds the blocked write.
            bool localCancel = false;
            bool localNotify = false;
            if (enforceSlowConsumerLocked(&localCancel, &localNotify))
            {
                if (doCancelCtx != nullptr && localCancel)
                {
                    *doCancelCtx = true;
                }
                if (notifySession != nullptr && localNotify)
                {
                    *notifySession = true;
                }
            }
            return;
        }
        if (mPendingFinish)
        {
            tryClaimDeferredFinishLocked(doFinish, finishSt);
            return;
        }
        if (mCancelled)
        {
            requestPendingFinishLocked(mSlot && mSlot->finishWithStatus
                    ? mSlot->finishStatus
                    : Status(StatusCode::CANCELLED, "session cancelled"));
            tryClaimDeferredFinishLocked(doFinish, finishSt);
            return;
        }
        if (!mSlot)
        {
            requestPendingFinishLocked(Status::OK);
            tryClaimDeferredFinishLocked(doFinish, finishSt);
            return;
        }

        // Check C++ slow-consumer hard backpressure before writing next frame.
        {
            bool localCancel = false;
            bool localNotify = false;
            if (enforceSlowConsumerLocked(&localCancel, &localNotify))
            {
                if (notifySession != nullptr && localNotify)
                {
                    *notifySession = true;
                }
                else if (localNotify)
                {
                    mState->eventCv.notify_one();
                }
            }
        }

        if (!mSlot->outbox.empty())
        {
            OutboundSessionMsg item = std::move(mSlot->outbox.front());
            mSlot->outbox.pop_front();
            mSlot->outboxBytes = (mSlot->outboxBytes > item.byteSize) ? (mSlot->outboxBytes - item.byteSize) : 0;

            // C++ backlog frame coalescing: if multiple Frame messages sit back-to-back ahead of
            // any barrier and backlog exceeds merge threshold, merge them in C++ before StartWrite.
            uint64_t unconsumedFrames = (mSlot->emittedFrameSeq > mSlot->consumedFrameSeq)
                ? (mSlot->emittedFrameSeq - mSlot->consumedFrameSeq)
                : 0;
            size_t unconsumedBytes = mSlot->outboxBytes + mSlot->unackedBytes + item.byteSize;
            bool shouldCoalesce = item.isFrame && !mSlot->outbox.empty() && mSlot->outbox.front().isFrame
                && ((mSlot->mergeUnconsumedFrames > 0 && unconsumedFrames >= mSlot->mergeUnconsumedFrames)
                    || (mSlot->mergeUnconsumedBytes > 0 && unconsumedBytes >= mSlot->mergeUnconsumedBytes));

            if (shouldCoalesce && coalesceBatch != nullptr)
            {
                // Pop consecutive Frame messages up to maxFrameBytes (conservative pre-bound) and
                // release mState->mutex before running protobuf ParseFromString / coalesceFrameInto /
                // SerializeAsString so other sessions and Health/GetLoad are never blocked.
                coalesceBatch->maxRowsPerFrame = mSlot->maxRowsPerFrame;
                coalesceBatch->maxFrameBytes = mSlot->maxFrameBytes;
                coalesceBatch->emittedFrameSeqSnapshot = mSlot->emittedFrameSeq;
                size_t accumBytes = item.byteSize;
                coalesceBatch->items.push_back(std::move(item));
                while (!mSlot->outbox.empty() && mSlot->outbox.front().isFrame)
                {
                    if (mSlot->maxFrameBytes > 0 && accumBytes + mSlot->outbox.front().byteSize > mSlot->maxFrameBytes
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
                mWriting = true;
                return;
            }
            if (shouldCoalesce)
            {
                pb::ServerMessage baseMsg;
                if (baseMsg.ParseFromString(item.serialized) && baseMsg.has_frame())
                {
                    // Intentionally preserve maxSeq (not contiguous renumbering) so client
                    // consumed_frame_seq stays aligned with Python's unacked_frames / unacked_bytes
                    // tracking across all absorbed frames.
                    uint64_t maxSeq = baseMsg.frame().frame_seq();
                    uint64_t mergedCount = 0;
                    while (!mSlot->outbox.empty() && mSlot->outbox.front().isFrame)
                    {
                        pb::ServerMessage nextMsg;
                        if (!nextMsg.ParseFromString(mSlot->outbox.front().serialized) || !nextMsg.has_frame())
                        {
                            break;
                        }
                        if (!coalesceFrameInto(*baseMsg.mutable_frame(), nextMsg.frame(), mSlot->maxRowsPerFrame,
                                mSlot->maxFrameBytes))
                        {
                            break;
                        }
                        maxSeq = std::max(maxSeq, nextMsg.frame().frame_seq());
                        size_t nextSz = mSlot->outbox.front().byteSize;
                        mSlot->outbox.pop_front();
                        mSlot->outboxBytes = (mSlot->outboxBytes > nextSz) ? (mSlot->outboxBytes - nextSz) : 0;
                        ++mergedCount;
                    }
                    uint64_t seq = (maxSeq > 0) ? maxSeq : (mSlot->emittedFrameSeq + 1);
                    mSlot->emittedFrameSeq = std::max(mSlot->emittedFrameSeq, seq);
                    if (mergedCount > 0)
                    {
                        mState->coalescedFrameCount.fetch_add(mergedCount, std::memory_order_relaxed);
                        baseMsg.mutable_frame()->set_frame_seq(seq);
                        item.serialized = baseMsg.SerializeAsString();
                        item.byteSize = item.serialized.size();
                    }
                    else if (baseMsg.frame().frame_seq() != seq)
                    {
                        baseMsg.mutable_frame()->set_frame_seq(seq);
                        item.serialized = baseMsg.SerializeAsString();
                        item.byteSize = item.serialized.size();
                    }
                    item.frameSeq = seq;
                }
            }
            else if (item.isFrame)
            {
                // Single-frame hot path: read frame_seq via zero-allocation wire peek (or pre-parsed
                // item.frameSeq) so mState->mutex is never held across full protobuf deserialization.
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
                        uint64_t parsedSeq = msg.frame().frame_seq();
                        uint64_t seq = (parsedSeq > 0) ? parsedSeq : (mSlot->emittedFrameSeq + 1);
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

            if (item.isFrame && item.frameSeq > 0)
            {
                mSlot->unackedFrames.emplace_back(item.frameSeq, item.byteSize);
                mSlot->unackedBytes += item.byteSize;
                updateStallTimerLocked(*mSlot, steadyNowNs());
            }

            mLastWriteWasEngineDead = item.isEngineDead;
            mInflightWriteIsFrame = item.isFrame;
            if (item.isFrame)
            {
                mInflightWriteSerialized = item.serialized;
            }
            else
            {
                mInflightWriteSerialized.clear();
            }
            mWriteBuf = toBuffer(item.serialized);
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

    std::shared_ptr<SharedState> mState;
    std::shared_ptr<SessionSlot> mSlot;
    grpc::CallbackServerContext* mCtx = nullptr;
    bool mCtxAlive = true;
    uint64_t mStreamId = 0;
    ByteBuffer mReadBuf;
    ByteBuffer mWriteBuf;
    std::string mInflightWriteSerialized;
    bool mInflightWriteIsFrame = false;
    std::atomic<uint32_t> mHolds{1};
    uint32_t mReadLaunchDepth = 0;
    bool mReading = true;
    bool mReadPaused = false;
    bool mWriting = false;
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

class UnaryCallReactor final : public grpc::ServerGenericBidiReactor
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
        std::string reqData = toString(mReqBuf);

        // Guardrail #3: ControlService.Health(probe=false) answered directly in C++ without GIL.
        if (mFastControlHealth)
        {
            pb::HealthRequest hreq;
            if (hreq.ParseFromString(reqData) && !hreq.probe())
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
                        int st = mState->healthState;
                        bool alive = (st != static_cast<int>(pb::HEALTH_STATE_DEAD));
                        // Align with Python control_servicer.py: during graceful DRAINING
                        // (HEALTH_STATE_NOT_SERVING while executor is alive and healthy),
                        // executor_loop and transceiver remain ok=true; they are only unhealthy
                        // when engine is DEAD or explicitly reported unhealthy.
                        bool executorOk = alive && mState->healthExecutorOk;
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
                mRespBuf = toBuffer(hresp.SerializeAsString());
                StartWriteAndFinish(&mRespBuf, grpc::WriteOptions(), Status::OK);
                return;
            }
        }

        bool finishNow = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mReading = false;
            if (mFinished)
            {
                return;
            }
            if (mCancelled)
            {
                mFinished = true;
                finishNow = true;
                finishSt = Status(StatusCode::CANCELLED, "call cancelled");
            }
            else if (mState->stopped.load(std::memory_order_relaxed))
            {
                mFinished = true;
                finishNow = true;
                finishSt = Status(StatusCode::UNAVAILABLE, "server stopped");
            }
            else if (isControlQueueBackpressuredLocked(*mState))
            {
                mFinished = true;
                finishNow = true;
                finishSt = Status(StatusCode::RESOURCE_EXHAUSTED, "control queue overloaded");
            }
            else
            {
                mCallId = mState->nextId++;
                mRegistered = true;
                mState->unaryCalls[mCallId] = this;
                EventItem ev;
                ev.kind = kUnaryCall;
                ev.id = mCallId;
                ev.method = mMethod;
                ev.payload = std::move(reqData);
                ev.metadata = std::move(mMetadata);
                pushControlEventLocked(*mState, std::move(ev));
            }
        }
        if (finishNow)
        {
            Finish(finishSt);
            return;
        }
        mState->controlCv.notify_one();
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
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            if (!mReading && !mFinished && mRegistered && mState->unaryCalls.erase(mCallId) > 0)
            {
                mFinished = true;
                finishNow = true;
            }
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
    std::atomic<uint32_t> mHolds{1};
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

class ServerStreamReactor final : public grpc::ServerGenericBidiReactor
{
public:
    ServerStreamReactor(std::shared_ptr<SharedState> state, std::string method, grpc::CallbackServerContext* ctx)
        : mState(std::move(state))
        , mMethod(std::move(method))
        , mMetadata(extractMetadata(ctx))
    {
        ReactorHoldGuard guard(this);
        StartRead(&mReqBuf);
    }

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
                Finish(Status(StatusCode::CANCELLED, "stream read failed"));
            }
            return;
        }
        std::string reqData = toString(mReqBuf);
        bool finishNow = false;
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mReading = false;
            if (mFinished)
            {
                return;
            }
            if (mCancelled)
            {
                mFinished = true;
                finishNow = true;
                finishSt = Status(StatusCode::CANCELLED, "stream cancelled");
            }
            else if (mState->stopped.load(std::memory_order_relaxed))
            {
                mFinished = true;
                finishNow = true;
                finishSt = Status(StatusCode::UNAVAILABLE, "server stopped");
            }
            else if (isControlQueueBackpressuredLocked(*mState))
            {
                mFinished = true;
                finishNow = true;
                finishSt = Status(StatusCode::RESOURCE_EXHAUSTED, "control queue overloaded");
            }
            else
            {
                mCallId = mState->nextId++;
                mRegistered = true;
                mState->serverStreams[mCallId] = this;
                EventItem ev;
                ev.kind = kServerStreamOpen;
                ev.id = mCallId;
                ev.method = mMethod;
                ev.payload = std::move(reqData);
                ev.metadata = std::move(mMetadata);
                pushControlEventLocked(*mState, std::move(ev));
            }
        }
        if (finishNow)
        {
            Finish(finishSt);
            return;
        }
        mState->controlCv.notify_one();
    }

    bool enqueueWriteLocked(std::string data, bool* shouldWrite)
    {
        *shouldWrite = false;
        if (mFinished || mCancelled || mFinishPending)
        {
            return false;
        }
        mOutbox.push_back(std::move(data));
        if (!mWriting)
        {
            mWriteBuf = toBuffer(mOutbox.front());
            mOutbox.pop_front();
            mWriting = true;
            addHold();
            *shouldWrite = true;
        }
        return true;
    }

    void requestFinishLocked(Status status, bool* shouldFinish)
    {
        *shouldFinish = false;
        if (mFinished)
        {
            return;
        }
        mFinishPending = true;
        mFinishStatus = std::move(status);
        if (!mFinishStatus.ok())
        {
            // Non-OK aborts/shutdown must not drain stale queued chunks before delivering error.
            mOutbox.clear();
        }
        if (!mWriting)
        {
            mFinished = true;
            addHold();
            *shouldFinish = true;
        }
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
        Status finishSt = Status::OK;
        {
            std::lock_guard lock(mState->mutex);
            mWriting = false;
            if (!ok || mCancelled)
            {
                mOutbox.clear();
                if (!mFinished)
                {
                    mFinished = true;
                    doFinish = true;
                    finishSt = (mFinishPending && !mFinishStatus.ok())
                        ? mFinishStatus
                        : Status(StatusCode::CANCELLED, "stream write failed");
                }
            }
            else if (mFinishPending && !mFinishStatus.ok())
            {
                mOutbox.clear();
                if (!mFinished)
                {
                    mFinished = true;
                    doFinish = true;
                    finishSt = mFinishStatus;
                }
            }
            else if (!mOutbox.empty())
            {
                mWriteBuf = toBuffer(mOutbox.front());
                mOutbox.pop_front();
                mWriting = true;
                writeAgain = true;
            }
            else if (mFinishPending && !mFinished)
            {
                mFinished = true;
                doFinish = true;
                finishSt = mFinishStatus;
            }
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
        {
            std::lock_guard lock(mState->mutex);
            mCancelled = true;
            mOutbox.clear();
            if (mRegistered)
            {
                EventItem ev;
                ev.kind = kCallCancelled;
                ev.id = mCallId;
                ev.method = mMethod;
                pushControlEventLocked(*mState, std::move(ev));
            }
            if (!mReading && !mWriting && !mFinished)
            {
                mFinished = true;
                doFinish = true;
            }
        }
        mState->controlCv.notify_one();
        if (doFinish)
        {
            Finish(Status(StatusCode::CANCELLED, "stream cancelled"));
        }
    }

    void OnDone() override
    {
        {
            std::lock_guard lock(mState->mutex);
            if (mRegistered)
            {
                mState->serverStreams.erase(mCallId);
            }
        }
        removeHold();
    }

private:
    std::shared_ptr<SharedState> mState;
    std::string mMethod;
    std::vector<std::pair<std::string, std::string>> mMetadata;
    uint64_t mCallId = 0;
    std::atomic<uint32_t> mHolds{1};
    bool mReading = true;
    bool mRegistered = false;
    ByteBuffer mReqBuf;
    ByteBuffer mWriteBuf;
    std::deque<std::string> mOutbox;
    bool mWriting = false;
    bool mFinishPending = false;
    Status mFinishStatus = Status::OK;
    bool mCancelled = false;
    bool mFinished = false;
};

// ---------------------------------------------------------------------------
// Generic Client-Streaming Reactor (BlobService.UploadBlob)
// ---------------------------------------------------------------------------

class ClientStreamReactor final : public grpc::ServerGenericBidiReactor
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
        // Copy potentially multi-MB UploadBlob chunk outside mState->mutex (NATIVE-12).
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
                ev.kind = kClientStreamEof;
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
                ev.kind = kClientStreamMsg;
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
    void replyLocked(std::string_view data, bool* doFinishNow)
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
            mRespBuf = toBuffer(data);
            *doFinishNow = true;
        }
        else
        {
            mPendingResp = toBuffer(data);
            mHasPendingReply = true;
        }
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
            if (mRegistered && mState->clientStreams.erase(mCallId) > 0)
            {
                EventItem ev;
                ev.kind = kCallCancelled;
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
    std::atomic<uint32_t> mHolds{1};
    uint32_t mReadLaunchDepth = 0;
    bool mReading = true;
    bool mReadPaused = false;
    bool mRegistered = false;
    bool mSentMeta = false;
    bool mCancelled = false;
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

        // 1. Standard grpc.health.v1.Health (v1.1 P-1) — answered directly in C++, zero GIL.
        if (method == kHealthCheckMethod)
        {
            auto st = mState;
            return new ImmediateUnaryReactor(st,
                [st](std::string const& reqBytes, std::string* respBytes) -> Status
                {
                    hpb::HealthCheckRequest req;
                    if (!req.ParseFromString(reqBytes))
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
                    *respBytes = resp.SerializeAsString();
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
                    return new ImmediateUnaryReactor(mState,
                        [snap = std::move(snap)](std::string const&, std::string* respBytes) -> Status
                        {
                            *respBytes = snap;
                            return Status::OK;
                        });
                }
            }

            if (rpc == "SubscribeKvEvents")
            {
                return new ServerStreamReactor(mState, method, ctx);
            }
            return new UnaryCallReactor(mState, method, ctx);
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
    NativeEngineGrpcServer(std::string const& bindAddress, int maxMessageBytes, std::string const& coreAffinity)
        : mState(std::make_shared<SharedState>())
        , mService(mState)
    {
        mState->grpcCoreAffinity = coreAffinity;
        int const maxBytes = (maxMessageBytes > 0) ? maxMessageBytes : kMaxGrpcMessageBytes;

        grpc::ServerBuilder builder;
        builder.AddListeningPort(bindAddress, grpc::InsecureServerCredentials(), &mBoundPort);
        builder.RegisterCallbackGenericService(&mService);
        builder.SetMaxReceiveMessageSize(maxBytes);
        builder.SetMaxSendMessageSize(maxBytes);
        builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIME_MS, 30000);
        builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 10000);
        builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
        builder.AddChannelArgument(GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA, 0);
        builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS, 10000);
        builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);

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

    // Set C++ HealthState (updates standard grpc.health.v1 Check + active Watch streams, zero GIL).
    // DEAD is sticky (CB-05): once HEALTH_STATE_DEAD is recorded, transitions back to non-DEAD are ignored.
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
                // During normal graceful drain (NOT_SERVING with empty/draining message),
                // executor_loop and transceiver remain healthy; only mark unhealthy when an
                // explicit unhealthy error message is supplied.
                mState->healthExecutorOk = (message.find("unhealthy") == std::string::npos
                    && message.find("dead") == std::string::npos && message.find("fatal") == std::string::npos);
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
    void setLoadSnapshot(nb::bytes const& data)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        std::lock_guard lock(mState->mutex);
        mState->cachedLoadBytes = std::move(copy);
        mState->cachedLoadUpdatedSteadyNs = steadyNowNs();
    }

    // Configure per-session C++ coalescing & backpressure limits after SessionOpen.
    void configureSession(uint64_t streamId, uint32_t maxRowsPerFrame, uint32_t maxFrameBytes,
        uint32_t mergeUnconsumedFrames, uint64_t mergeUnconsumedBytes, uint64_t hardUnconsumedBytes,
        uint32_t stallTimeoutMs)
    {
        nb::gil_scoped_release release;
        std::lock_guard lock(mState->mutex);
        auto it = mState->sessions.find(streamId);
        if (it == mState->sessions.end())
        {
            return;
        }
        auto& s = *it->second;
        s.maxRowsPerFrame = maxRowsPerFrame;
        s.maxFrameBytes = maxFrameBytes;
        s.mergeUnconsumedFrames = mergeUnconsumedFrames;
        s.mergeUnconsumedBytes = mergeUnconsumedBytes;
        s.hardUnconsumedBytes = hardUnconsumedBytes;
        s.stallTimeoutMs = stallTimeoutMs;
    }

    // Poll next batch of SessionService events (blocks without GIL up to timeout seconds).
    // Also sweeps active sessions for stall timeouts (NATIVE-03) and resumes any session readers
    // paused by inbound queue backpressure (SEC-01) once sessionEvents drains below low-water mark.
    nb::object takeSessionEvents(std::optional<double> timeout)
    {
        std::deque<EventItem> batch;
        std::vector<SessionReactor*> readersToResume;
        std::vector<SessionReactor*> stalledToCancel;
        std::vector<std::pair<SessionReactor*, Status>> stalledToFinish;
        bool stoppedEmpty = false;
        {
            nb::gil_scoped_release release;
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
                // Periodically enforce slow-consumer stall timeouts across active sessions even
                // when StartWrite() is stalled in HTTP/2 flow control (mWriting == true).
                if (!mState->stopped.load(std::memory_order_relaxed))
                {
                    for (auto& [id, slot] : mState->sessions)
                    {
                        if (!slot || slot->closing || slot->finishWithStatus || slot->reactor == nullptr)
                        {
                            continue;
                        }
                        if (slot->stallTimeoutMs == 0 && slot->hardUnconsumedBytes == 0)
                        {
                            continue;
                        }
                        bool doCancelCtx = false;
                        bool notifyUnused = false;
                        if (slot->reactor->enforceSlowConsumerLocked(&doCancelCtx, &notifyUnused))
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
                                slot->reactor->prepareNextForExternalLocked(&doWrite, &doFinish, &finishSt);
                                if (doFinish)
                                {
                                    slot->reactor->addHold();
                                    stalledToFinish.emplace_back(slot->reactor, std::move(finishSt));
                                }
                            }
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
                        std::vector<SessionReactor*> paused;
                        paused.swap(mState->pausedSessionReaders);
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
    // Resumes any paused ClientStreamReactor readers once controlEvents drains below low-water mark (SEC-01).
    nb::object takeControlEvents(std::optional<double> timeout)
    {
        std::deque<EventItem> batch;
        std::vector<ClientStreamReactor*> readersToResume;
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
        }
        if (stoppedEmpty)
        {
            return nb::none();
        }
        return eventsToPython(batch);
    }

    // Guardrail #2: ALL send/reply/fail/finish methods copy Python bytes FIRST, then release GIL
    // before acquiring mutex or invoking gRPC StartWrite/Finish.
    bool sendSessionMessage(
        uint64_t streamId, nb::bytes const& data, bool isFrame, bool isNoticeBarrier, bool isEngineDead)
    {
        (void) isNoticeBarrier;
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        // Zero-allocation wire peek of frame_seq outside mState->mutex so single-frame hot path
        // does not parse protobuf under the global lock (NATIVE-12).
        uint64_t peekedSeq = 0;
        if (isFrame)
        {
            peekFrameSeqWire(copy, &peekedSeq);
        }
        SessionReactor* reactor = nullptr;
        bool doWrite = false;
        bool doFinish = false;
        bool doCancelCtx = false;
        bool notifySession = false;
        bool accepted = true;
        Status finishSt = Status::OK;
        SessionReactor::CoalesceBatch coalesceBatch;
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->sessions.find(streamId);
            if (it == mState->sessions.end() || it->second->closing || it->second->reactor == nullptr)
            {
                return false;
            }
            auto& slot = *it->second;
            OutboundSessionMsg msg;
            msg.byteSize = copy.size();
            msg.serialized = std::move(copy);
            msg.isFrame = isFrame;
            msg.isEngineDead = isEngineDead;
            msg.frameSeq = peekedSeq;
            slot.outboxBytes += msg.byteSize;
            slot.outbox.push_back(std::move(msg));
            reactor = slot.reactor;
            reactor->prepareNextForExternalLocked(
                &doWrite, &doFinish, &finishSt, &doCancelCtx, &notifySession, &coalesceBatch);
            if (slot.closing)
            {
                // Slow-consumer backpressure aborted this session on this enqueue (NATIVE-08):
                // return false so Python stops enqueuing immediately and runs non-OK cleanup.
                accepted = false;
            }
            bool const hasCoalesce = !coalesceBatch.items.empty();
            if (doWrite || doFinish || doCancelCtx || hasCoalesce)
            {
                reactor->addHold();
            }
        }
        bool const hasCoalesce = !coalesceBatch.items.empty();
        if (notifySession)
        {
            mState->eventCv.notify_one();
        }
        if (doCancelCtx)
        {
            reactor->tryCancelContext();
        }
        if (hasCoalesce)
        {
            reactor->runCoalescedWrite(std::move(coalesceBatch));
        }
        else if (doWrite)
        {
            reactor->startPreparedWrite();
        }
        else if (doFinish)
        {
            reactor->finishNow(std::move(finishSt));
        }
        if (doWrite || doFinish || doCancelCtx || hasCoalesce)
        {
            reactor->removeHold();
        }
        return accepted;
    }

    void finishSession(uint64_t streamId, int grpcCode, std::string const& message)
    {
        nb::gil_scoped_release release;
        SessionReactor* reactor = nullptr;
        bool doWrite = false;
        bool doFinish = false;
        bool doCancelCtx = false;
        bool notifySession = false;
        Status finishSt = Status::OK;
        SessionReactor::CoalesceBatch coalesceBatch;
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->sessions.find(streamId);
            if (it == mState->sessions.end() || it->second->reactor == nullptr)
            {
                return;
            }
            auto& slot = *it->second;
            slot.closing = true;
            bool const hasPriorNonOk = slot.finishWithStatus && slot.finishStatus.error_code() != StatusCode::OK;
            slot.finishWithStatus = true;
            if (grpcCode != 0)
            {
                // Preserve an existing C++ slow-consumer / transport error status only if caller is
                // merely reporting generic CANCELLED; otherwise apply the explicit non-OK status.
                if (!hasPriorNonOk || static_cast<StatusCode>(grpcCode) != StatusCode::CANCELLED)
                {
                    slot.finishStatus = Status(static_cast<StatusCode>(grpcCode), message);
                }
                // Error aborts preserve unsent frames for Python handoff release and drop outbox.
                stashUnsentOutboxLocked(slot);
                slot.reactor->overridePendingFinishStatusLocked(slot.finishStatus, &doCancelCtx);
            }
            else if (!hasPriorNonOk)
            {
                slot.finishStatus = Status::OK;
            }
            reactor = slot.reactor;
            reactor->prepareNextForExternalLocked(
                &doWrite, &doFinish, &finishSt, &doCancelCtx, &notifySession, &coalesceBatch);
            bool const hasCoalesce = !coalesceBatch.items.empty();
            if (doWrite || doFinish || doCancelCtx || hasCoalesce)
            {
                reactor->addHold();
            }
        }
        bool const hasCoalesce = !coalesceBatch.items.empty();
        if (notifySession)
        {
            mState->eventCv.notify_one();
        }
        if (doCancelCtx)
        {
            reactor->tryCancelContext();
        }
        if (hasCoalesce)
        {
            reactor->runCoalescedWrite(std::move(coalesceBatch));
        }
        else if (doWrite)
        {
            reactor->startPreparedWrite();
        }
        else if (doFinish)
        {
            reactor->finishNow(std::move(finishSt));
        }
        if (doWrite || doFinish || doCancelCtx || hasCoalesce)
        {
            reactor->removeHold();
        }
    }

    nb::list drainUnsentSessionMessages(uint64_t streamId)
    {
        std::vector<std::string> drained;
        {
            nb::gil_scoped_release release;
            std::lock_guard lock(mState->mutex);
            if (auto it = mState->sessions.find(streamId); it != mState->sessions.end())
            {
                auto& slot = *it->second;
                bool const nonOkClosing = slot.closing && slot.finishStatus.error_code() != StatusCode::OK;
                if (nonOkClosing || slot.detached)
                {
                    stashUnsentOutboxLocked(slot);
                }
                if (!slot.unsentMessages.empty())
                {
                    drained.insert(drained.end(), std::make_move_iterator(slot.unsentMessages.begin()),
                        std::make_move_iterator(slot.unsentMessages.end()));
                    slot.unsentMessages.clear();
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

    void replyUnary(uint64_t callId, nb::bytes const& data)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        UnaryCallReactor* reactor = nullptr;
        ClientStreamReactor* clientStream = nullptr;
        bool finishClientStreamNow = false;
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
                }
            }
            else
            {
                auto cit = mState->clientStreams.find(callId);
                if (cit != mState->clientStreams.end())
                {
                    clientStream = cit->second;
                    clientStream->replyLocked(copy, &finishClientStreamNow);
                    if (finishClientStreamNow)
                    {
                        clientStream->addHold();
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
    }

    void failCall(uint64_t callId, int grpcCode, std::string const& message)
    {
        nb::gil_scoped_release release;
        UnaryCallReactor* unary = nullptr;
        ClientStreamReactor* cstream = nullptr;
        ServerStreamReactor* sstream = nullptr;
        bool finishCstreamNow = false;
        bool finishSstream = false;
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
                sstream->requestFinishLocked(st, &finishSstream);
            }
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
    }

    bool sendServerStream(uint64_t callId, nb::bytes const& data)
    {
        std::string copy(data.c_str(), data.size());
        nb::gil_scoped_release release;
        ServerStreamReactor* reactor = nullptr;
        bool shouldWrite = false;
        bool accepted = false;
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->serverStreams.find(callId);
            if (it == mState->serverStreams.end())
            {
                return false;
            }
            reactor = it->second;
            accepted = reactor->enqueueWriteLocked(std::move(copy), &shouldWrite);
        }
        if (shouldWrite && reactor != nullptr)
        {
            reactor->startPreparedWrite();
            reactor->removeHold();
        }
        return accepted;
    }

    void finishServerStream(uint64_t callId, int grpcCode, std::string const& message)
    {
        nb::gil_scoped_release release;
        ServerStreamReactor* reactor = nullptr;
        bool shouldFinish = false;
        Status st = (grpcCode == 0) ? Status::OK : Status(static_cast<StatusCode>(grpcCode), message);
        {
            std::lock_guard lock(mState->mutex);
            auto it = mState->serverStreams.find(callId);
            if (it == mState->serverStreams.end())
            {
                return;
            }
            reactor = it->second;
            reactor->requestFinishLocked(st, &shouldFinish);
        }
        if (shouldFinish && reactor != nullptr)
        {
            reactor->finishNow(st);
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
                // Another thread already claimed shutdown and is running Shutdown()/Wait() (NATIVE-10).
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
        std::vector<SessionReactor*> sessionsToWrite;
        std::vector<std::pair<SessionReactor*, SessionReactor::CoalesceBatch>> sessionsToCoalesce;
        std::vector<std::pair<SessionReactor*, Status>> sessionsToFinish;
        {
            std::lock_guard lock(mState->mutex);
            mState->stopped.store(true, std::memory_order_release);
            // Clear paused-reader lists on shutdown so no stale pointers linger; reactors finish below.
            mState->pausedSessionReaders.clear();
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
                r->requestFinishLocked(shutdownStatus, &fin);
                if (fin)
                {
                    sstreamsToFinish.emplace_back(r, shutdownStatus);
                }
            }
            for (auto& [id, slot] : mState->sessions)
            {
                // Preserve any queued DRAINING / ENGINE_DEAD notice or tail frames already in
                // slot->outbox so they drain cleanly before server->Shutdown(deadline) forces close (B-07).
                // Only set closing + finishWithStatus once outbox has been drained, or use
                // shutdownStatus when force-closing an empty/idle session that has no explicit status.
                slot->closing = true;
                if (!slot->finishWithStatus)
                {
                    slot->finishWithStatus = true;
                    // When pending terminal notices/frames are queued, finish cleanly with OK after
                    // flushing them; when no frames are queued, mark UNAVAILABLE so synchronous
                    // drainUnsentSessionMessages() sees nonOkClosing if needed.
                    slot->finishStatus = slot->outbox.empty() ? shutdownStatus : Status::OK;
                }
                if (slot->reactor != nullptr)
                {
                    bool doWrite = false;
                    bool doFinish = false;
                    Status finishSt = Status::OK;
                    SessionReactor::CoalesceBatch coalesceBatch;
                    slot->reactor->prepareNextForExternalLocked(
                        &doWrite, &doFinish, &finishSt, nullptr, nullptr, &coalesceBatch);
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
            mState->eventCv.notify_all();
            mState->controlCv.notify_all();
        }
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
            out.append(
                nb::make_tuple(ev.kind, ev.id, ev.method, nb::bytes(ev.payload.data(), ev.payload.size()), metaList));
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
    m.attr("EVT_SESSION_OPENED") = static_cast<int>(kSessionOpened);
    m.attr("EVT_SESSION_MESSAGE") = static_cast<int>(kSessionMessage);
    m.attr("EVT_SESSION_CLIENT_EOF") = static_cast<int>(kSessionClientEof);
    m.attr("EVT_SESSION_CANCELLED") = static_cast<int>(kSessionCancelled);
    m.attr("EVT_SESSION_UNSENT_FRAME") = static_cast<int>(kSessionUnsentFrame);
    m.attr("EVT_UNARY_CALL") = static_cast<int>(kUnaryCall);
    m.attr("EVT_SERVER_STREAM_OPEN") = static_cast<int>(kServerStreamOpen);
    m.attr("EVT_CLIENT_STREAM_MSG") = static_cast<int>(kClientStreamMsg);
    m.attr("EVT_CLIENT_STREAM_EOF") = static_cast<int>(kClientStreamEof);
    m.attr("EVT_CALL_CANCELLED") = static_cast<int>(kCallCancelled);

    nb::class_<NativeEngineGrpcServer>(m, "NativeEngineGrpcServer",
        "Rank-0 C++ gRPC Callback server for trtllm.engine.v1 via nanobind. "
        "All gRPC network I/O, grpc.health.v1, backlog frame coalescing, and consumed_frame_seq "
        "backpressure run on C++ callback threads without holding the Python GIL.")
        .def(nb::init<std::string const&, int, std::string const&>(), nb::arg("bind_address"),
            nb::arg("max_message_bytes") = kMaxGrpcMessageBytes, nb::arg("core_affinity") = std::string())
        .def_prop_ro("port", &NativeEngineGrpcServer::port)
        .def_prop_ro("coalesced_frame_count", &NativeEngineGrpcServer::coalescedFrameCount)
        .def("set_health_state", &NativeEngineGrpcServer::setHealthState, nb::arg("health_state"),
            nb::arg("message") = std::string(), nb::arg("transfer_backend") = std::string(),
            nb::arg("active_handoffs") = 0u, nb::arg("executor_ok") = nb::none())
        .def("set_load_snapshot", &NativeEngineGrpcServer::setLoadSnapshot, nb::arg("data"))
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
#endif
