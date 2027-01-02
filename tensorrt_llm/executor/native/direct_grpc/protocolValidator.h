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

#include "direct_grpc/disaggWire.h"
#include "engine/v1/capabilities.pb.h"
#include "engine/v1/common.pb.h"
#include "engine/v1/request.pb.h"
#include "engine/v1/session.pb.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace tensorrt_llm::executor::direct_grpc
{

//! Truncate a UTF-8 string to at most maxBytes without splitting a multibyte UTF-8 codepoint.
[[nodiscard]] inline std::string truncateUtf8(std::string_view raw, size_t maxBytes)
{
    if (raw.size() <= maxBytes)
    {
        return std::string(raw);
    }
    size_t len = maxBytes;
    while (len > 0U && (static_cast<unsigned char>(raw[len]) & 0xC0U) == 0x80U)
    {
        --len;
    }
    return std::string(raw.substr(0U, len));
}

//! Per-process salted SplitMix64 hasher resisting adversarial uint64_t hash-collision DoS.
struct SplitMix64Hash
{
    [[nodiscard]] static uint64_t salt() noexcept
    {
        static uint64_t const sSalt = []() noexcept -> uint64_t
        {
            try
            {
                std::random_device rd;
                return (static_cast<uint64_t>(rd()) << 32U) ^ static_cast<uint64_t>(rd()) ^ 0x9E3779B97F4A7C15ULL;
            }
            catch (...)
            {
                auto const ticks = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
                return ticks ^ reinterpret_cast<uintptr_t>(&sSalt) ^ 0x9E3779B97F4A7C15ULL;
            }
        }();
        return sSalt;
    }

    [[nodiscard]] size_t operator()(uint64_t x) const noexcept
    {
        uint64_t z = x + salt();
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return static_cast<size_t>(z ^ (z >> 31U));
    }
};

using HandleSet = std::unordered_set<uint64_t, SplitMix64Hash>;

//! Highest trtllm.engine.v1 protocol version supported by the native direct-rank server.
constexpr uint32_t kDirectProtocolMajor = 1U;
constexpr uint32_t kDirectProtocolMinor = 4U;

//! Maximum token IDs allowed per Whisper suppression list in StopParams.
constexpr size_t kMaxSuppressTokenIds = 4096U;

//! Result of ProtocolVersion negotiation during SessionOpen.
struct NegotiatedVersion
{
    bool ok = false;              //!< True iff major matches kDirectProtocolMajor.
    uint32_t major = 0U;          //!< Negotiated major version.
    uint32_t effectiveMinor = 0U; //!< min(client.minor, kDirectProtocolMinor).
    std::string errorMessage{};   //!< Diagnostic message when ok == false.
};

//! One per-row rejection emitted by ProtocolValidator.
struct ValidationError
{
    uint32_t index = 0U;  //!< Zero-based index inside SubmitBatch.requests[].
    uint64_t handle = 0U; //!< Offending request handle (0 if unset).
    ::trtllm::engine::v1::ErrorCode code = ::trtllm::engine::v1::ERROR_CODE_INVALID_ARGUMENT;
    ::trtllm::engine::v1::RetryScope retryScope = ::trtllm::engine::v1::RETRY_SCOPE_NONE;
    std::string field{};   //!< Logical field name (required for UNSUPPORTED).
    std::string message{}; //!< Human-readable diagnostic message.
};

//! Session-level dynamic state consulted during SubmitBatch admission.
struct BatchAdmissionContext
{
    uint32_t effectiveMinor = kDirectProtocolMinor; //!< Session-negotiated minor version.
    bool draining = false;                          //!< True when server is draining.
    bool engineDead = false;                        //!< True when engine is fatally dead.
    bool softOverloaded = false;                    //!< True when session is at/above soft byte watermark.
    size_t currentInflight = 0U;                    //!< Currently active requests on this session.
    uint32_t maxInflightRequests = 0U;              //!< SessionLimits.max_inflight_requests (0 = unlimited).
    uint64_t maxRequestBytes = 0U;                  //!< SessionLimits.max_request_bytes (0 = unlimited).
    HandleSet const* activeHandles = nullptr;       //!< Live handles currently active in this session.
    HandleSet const* doneHandles = nullptr;         //!< Bounded recently-completed handles in this session.
};

//! Outcome of validating a whole SubmitBatch with per-row fault isolation.
struct BatchValidationResult
{
    std::vector<uint32_t> acceptedIndices{};   //!< Indices of accepted rows in arrival order.
    std::vector<ValidationError> rejections{}; //!< Rejected rows with exact index/handle/code/field/retryScope.
};

//! Negotiate session protocol version; fails only on major version mismatch.
[[nodiscard]] NegotiatedVersion negotiateProtocolVersion(::trtllm::engine::v1::ProtocolVersion const& clientVersion);

//! Sanitize an ErrorCode so older peers never receive enum values undefined in their effective minor.
[[nodiscard]] ::trtllm::engine::v1::ErrorCode sanitizeErrorCodeForMinor(
    ::trtllm::engine::v1::ErrorCode code, uint32_t effectiveMinor) noexcept;

//! Derive the protocol RetryScope for a request phase when an error is retryable.
[[nodiscard]] ::trtllm::engine::v1::RetryScope retryScopeForPhase(
    ::trtllm::engine::v1::Phase phase, bool retryable) noexcept;

//! Zero-GIL C++20 trtllm.engine.v1 capabilities filter and independent request validator.
//!
//! Validates every incoming request independently of frontend BaseLLM checks, enforces
//! negotiated minor-version field allowlists (never discarding effectiveMinor), and
//! isolates mixed-batch rejections per row.
class ProtocolValidator
{
public:
    explicit ProtocolValidator(::trtllm::engine::v1::Capabilities capabilities = {}, HmacKeyMap hmacKeys = {});

    //! Replace the capabilities snapshot atomically under caller synchronization.
    void setCapabilities(::trtllm::engine::v1::Capabilities capabilities);

    //! Replace HMAC verification keys used for SignedHandoff and RendezvousTicket validation.
    void setHmacKeys(HmacKeyMap hmacKeys);

    //! Return configured HMAC verification keys.
    [[nodiscard]] HmacKeyMap const& hmacKeys() const noexcept;

    //! Return the full (unfiltered) capabilities snapshot.
    [[nodiscard]] ::trtllm::engine::v1::Capabilities const& capabilities() const noexcept;

    //! Return a Capabilities snapshot filtered to features valid in effectiveMinor.
    [[nodiscard]] ::trtllm::engine::v1::Capabilities filterCapabilitiesForMinor(uint32_t effectiveMinor) const;

    //! Validate one Request against capabilities, protocol bounds, and effectiveMinor.
    [[nodiscard]] std::optional<ValidationError> validateRequest(::trtllm::engine::v1::Request const& request,
        uint32_t index, uint32_t effectiveMinor, uint64_t maxRequestBytes = 0U, size_t serializedBytes = 0U) const;

    //! Validate a whole SubmitBatch, recording per-row rejections and intra-batch duplicate handles.
    //! When prevalidated is non-null, precomputed per-row validateRequest() results are reused instead of
    //! re-running validateRequest() under the caller's session lock.
    [[nodiscard]] BatchValidationResult validateSubmitBatch(::trtllm::engine::v1::SubmitBatch const& batch,
        BatchAdmissionContext const& ctx,
        std::vector<std::optional<ValidationError>> const* prevalidated = nullptr) const;

    //! Populate a proto SubmitAck from a BatchValidationResult.
    static void populateSubmitAck(uint64_t batchSeq, BatchValidationResult const& result, uint32_t effectiveMinor,
        ::trtllm::engine::v1::SubmitAck& ackOut);

private:
    ::trtllm::engine::v1::Capabilities mCaps;
    HmacKeyMap mHmacKeys{};
};

} // namespace tensorrt_llm::executor::direct_grpc
