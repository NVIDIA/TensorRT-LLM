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

#include "engine/v1/capabilities.pb.h"
#include "engine/v1/common.pb.h"
#include "engine/v1/disagg.pb.h"
#include "engine/v1/request.pb.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace tensorrt_llm::executor::direct_grpc
{

//! Incremental RFC 6234 SHA-256 hasher (zero external crypto dependencies, zero GIL).
class Sha256Hasher
{
public:
    Sha256Hasher() noexcept;

    void update(void const* data, size_t len) noexcept;

    void update(std::string_view data) noexcept
    {
        update(data.data(), data.size());
    }

    [[nodiscard]] std::array<uint8_t, 32U> finalize() noexcept;

private:
    void transform(uint8_t const block[64U]) noexcept;

    uint32_t mState[8U]{};
    uint64_t mBitCount = 0U;
    uint8_t mBuffer[64U]{};
    size_t mBufLen = 0U;
};

//! One-shot SHA-256 returning raw 32-byte digest.
[[nodiscard]] std::array<uint8_t, 32U> sha256(std::string_view data) noexcept;

//! One-shot RFC 2104 HMAC-SHA256 returning raw 32-byte MAC.
[[nodiscard]] std::array<uint8_t, 32U> hmacSha256(std::string_view key, std::string_view data) noexcept;

//! Constant-time byte comparison resisting timing side channels.
[[nodiscard]] bool constantTimeEqual(std::string_view a, std::string_view b) noexcept;

//! Key map: key_id -> raw secret bytes.
using HmacKeyMap = std::unordered_map<std::string, std::string>;

//! Domain separation prefixes for SignedHandoff and RendezvousTicket MACs.
inline constexpr std::string_view kSignedHandoffDomain{"trtllm.engine.v1.SignedHandoff\0", 31U};
inline constexpr std::string_view kRendezvousTicketDomain{"trtllm.engine.v1.RendezvousTicket\0", 34U};

//! Outcome of verifying and unpacking a SignedHandoff without re-encoding handoff_bytes.
struct UnpackHandoffResult
{
    bool ok = false;
    ::trtllm::engine::v1::ErrorCode errorCode = ::trtllm::engine::v1::ERROR_CODE_HANDOFF_INVALID;
    std::string field{"disagg.handoff"};
    std::string message{};
    ::trtllm::engine::v1::KvHandoff handoff{};
};

//! Outcome of validating a disaggregated request against capabilities and handoff integrity.
struct DisaggValidationResult
{
    bool ok = false;
    ::trtllm::engine::v1::ErrorCode errorCode = ::trtllm::engine::v1::ERROR_CODE_UNSPECIFIED;
    ::trtllm::engine::v1::RetryScope retryScope = ::trtllm::engine::v1::RETRY_SCOPE_NONE;
    std::string field{};
    std::string message{};
    std::optional<::trtllm::engine::v1::KvHandoff> handoff{};
};

//! Sign a KvHandoff into a SignedHandoff envelope (empty key -> unsigned envelope).
[[nodiscard]] ::trtllm::engine::v1::SignedHandoff signHandoff(
    ::trtllm::engine::v1::KvHandoff const& handoff, std::string_view key, std::string_view keyId);

//! Verify MAC over raw handoff_bytes before parsing KvHandoff; never re-serializes handoff_bytes.
[[nodiscard]] UnpackHandoffResult verifyAndUnpackHandoff(::trtllm::engine::v1::SignedHandoff const& signedHandoff,
    HmacKeyMap const& keys, bool requireSignature, uint32_t maxHandoffBytes = 0U);

//! Compute canonical MAC for a RendezvousTicket and return signed copy.
[[nodiscard]] ::trtllm::engine::v1::RendezvousTicket signRendezvousTicket(
    ::trtllm::engine::v1::RendezvousTicket ticket, std::string_view key, std::string_view keyId);

//! Verify a RendezvousTicket's HMAC-SHA256 MAC and validity window.
[[nodiscard]] DisaggValidationResult verifyRendezvousTicket(::trtllm::engine::v1::RendezvousTicket const& ticket,
    HmacKeyMap const& keys, bool requireSignature, uint64_t nowUnixMs, uint64_t maxClockSkewMs = 30000U);

//! Compute canonical v1 SHA-256 request_digest over the context/generation consistency allowlist.
[[nodiscard]] std::string computeRequestDigestV1(::trtllm::engine::v1::Request const& request);

//! Validate a disaggregated Request (CONTEXT_ONLY / GENERATION_ONLY) with ErrorCode 100..109 semantics.
[[nodiscard]] DisaggValidationResult validateDisaggRequest(::trtllm::engine::v1::Request const& request,
    ::trtllm::engine::v1::Capabilities const& caps, HmacKeyMap const& keys, uint64_t nowUnixMs,
    uint64_t maxClockSkewMs = 30000U);

//! Classify a runtime post-admission disagg error message into ErrorCode 106..109 (or INTERNAL).
[[nodiscard]] ::trtllm::engine::v1::ErrorCode classifyDisaggRuntimeError(std::string_view errorMessage) noexcept;

} // namespace tensorrt_llm::executor::direct_grpc
