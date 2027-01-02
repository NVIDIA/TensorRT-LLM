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

#include "direct_grpc/disaggWire.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

namespace tensorrt_llm::executor::direct_grpc
{

namespace pbv1 = ::trtllm::engine::v1;

namespace
{

constexpr uint32_t kSha256K[64U] = {0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
    0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U,
    0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U,
    0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U, 0x1e376c08U, 0x2748774cU,
    0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

inline void appendU8(std::string& out, uint8_t v)
{
    out.push_back(static_cast<char>(v));
}

inline void appendU32Le(std::string& out, uint32_t v)
{
    char buf[4U];
    buf[0U] = static_cast<char>(v & 0xFFU);
    buf[1U] = static_cast<char>((v >> 8U) & 0xFFU);
    buf[2U] = static_cast<char>((v >> 16U) & 0xFFU);
    buf[3U] = static_cast<char>((v >> 24U) & 0xFFU);
    out.append(buf, 4U);
}

inline void appendI32Le(std::string& out, int32_t v)
{
    appendU32Le(out, static_cast<uint32_t>(v));
}

inline void appendU64Le(std::string& out, uint64_t v)
{
    appendU32Le(out, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    appendU32Le(out, static_cast<uint32_t>(v >> 32U));
}

inline void appendF32Le(std::string& out, float v)
{
    uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    appendU32Le(out, bits);
}

inline void appendLengthPrefixed(std::string& out, std::string_view sv)
{
    appendU32Le(out, static_cast<uint32_t>(sv.size()));
    out.append(sv.data(), sv.size());
}

std::string buildSignedHandoffMacInput(std::string_view keyId, std::string_view handoffBytes)
{
    std::string input;
    input.reserve(kSignedHandoffDomain.size() + 4U + keyId.size() + handoffBytes.size());
    input.append(kSignedHandoffDomain.data(), kSignedHandoffDomain.size());
    appendLengthPrefixed(input, keyId);
    input.append(handoffBytes.data(), handoffBytes.size());
    return input;
}

std::string buildRendezvousTicketMacInput(pbv1::RendezvousTicket const& ticket)
{
    std::string input;
    input.reserve(kRendezvousTicketDomain.size() + ticket.ctx_instance_id().size() + ticket.transfer_backend().size()
        + ticket.endpoint().size() + ticket.key_id().size() + 48U);
    input.append(kRendezvousTicketDomain.data(), kRendezvousTicketDomain.size());
    appendLengthPrefixed(input, ticket.ctx_instance_id());
    appendLengthPrefixed(input, ticket.transfer_backend());
    appendU8(input, ticket.has_attention_dp_rank() ? 1U : 0U);
    appendU32Le(input, ticket.has_attention_dp_rank() ? ticket.attention_dp_rank() : 0U);
    appendLengthPrefixed(input, ticket.endpoint());
    appendU64Le(input, ticket.issued_at_unix_ms());
    appendU32Le(input, ticket.ttl_ms());
    appendLengthPrefixed(input, ticket.key_id());
    return input;
}

uint64_t currentUnixMs() noexcept
{
    auto const now = std::chrono::system_clock::now().time_since_epoch();
    auto const ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    return (ms > 0) ? static_cast<uint64_t>(ms) : 1U;
}

template <typename BuildMacInputFn>
std::optional<std::string> verifyHmacSha256Envelope(std::string_view subject, std::string_view keyId,
    std::string_view mac, HmacKeyMap const& keys, bool requireSignature, BuildMacInputFn&& buildMacInput)
{
    if (!keyId.empty() && mac.empty())
    {
        return std::string(subject) + " carries key_id with empty mac";
    }
    if (!requireSignature && mac.empty())
    {
        return std::nullopt;
    }
    if (keyId.empty())
    {
        return std::string(subject) + " missing required HMAC key_id";
    }
    if (mac.size() != 32U)
    {
        return std::string(subject) + " missing or malformed 32-byte HMAC-SHA256 signature";
    }
    auto const it = keys.find(std::string(keyId));
    if (it == keys.end() || it->second.empty())
    {
        return std::string(subject) + " references unknown HMAC key_id";
    }
    std::string const macInput = buildMacInput();
    auto const expected = hmacSha256(it->second, macInput);
    std::string_view const expectedView(reinterpret_cast<char const*>(expected.data()), expected.size());
    if (!constantTimeEqual(expectedView, mac))
    {
        return std::string(subject) + " HMAC-SHA256 verification failed";
    }
    return std::nullopt;
}

template <typename RepeatedContainer, typename Value>
bool containsRepeated(RepeatedContainer const& values, Value const& target) noexcept
{
    // Explicit index loop avoids protobuf RepeatedField iterator symbols leaking from the leaf .so.
    for (int i = 0; i < values.size(); ++i)
    {
        if (values.Get(i) == target)
        {
            return true;
        }
    }
    return false;
}

template <typename RepeatedContainer>
bool isKeyIdAllowed(std::string_view keyId, RepeatedContainer const& allowedKeyIds) noexcept
{
    return allowedKeyIds.empty() || containsRepeated(allowedKeyIds, keyId);
}

} // namespace

Sha256Hasher::Sha256Hasher() noexcept
    : mState{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU, 0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U}
{
}

void Sha256Hasher::transform(uint8_t const block[64U]) noexcept
{
    uint32_t w[64U];
    for (size_t i = 0U; i < 16U; ++i)
    {
        w[i] = (static_cast<uint32_t>(block[i * 4U]) << 24U) | (static_cast<uint32_t>(block[i * 4U + 1U]) << 16U)
            | (static_cast<uint32_t>(block[i * 4U + 2U]) << 8U) | static_cast<uint32_t>(block[i * 4U + 3U]);
    }
    for (size_t i = 16U; i < 64U; ++i)
    {
        uint32_t const s0 = std::rotr(w[i - 15U], 7) ^ std::rotr(w[i - 15U], 18) ^ (w[i - 15U] >> 3U);
        uint32_t const s1 = std::rotr(w[i - 2U], 17) ^ std::rotr(w[i - 2U], 19) ^ (w[i - 2U] >> 10U);
        w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
    }

    uint32_t a = mState[0U];
    uint32_t b = mState[1U];
    uint32_t c = mState[2U];
    uint32_t d = mState[3U];
    uint32_t e = mState[4U];
    uint32_t f = mState[5U];
    uint32_t g = mState[6U];
    uint32_t h = mState[7U];

    for (size_t i = 0U; i < 64U; ++i)
    {
        uint32_t const s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        uint32_t const ch = (e & f) ^ ((~e) & g);
        uint32_t const temp1 = h + s1 + ch + kSha256K[i] + w[i];
        uint32_t const s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        uint32_t const maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t const temp2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    mState[0U] += a;
    mState[1U] += b;
    mState[2U] += c;
    mState[3U] += d;
    mState[4U] += e;
    mState[5U] += f;
    mState[6U] += g;
    mState[7U] += h;
}

void Sha256Hasher::update(void const* data, size_t len) noexcept
{
    if (len == 0U || data == nullptr)
    {
        return;
    }
    auto const* bytes = static_cast<uint8_t const*>(data);
    mBitCount += static_cast<uint64_t>(len) * 8ULL;
    size_t offset = 0U;
    if (mBufLen > 0U)
    {
        size_t const take = std::min(64U - mBufLen, len);
        std::memcpy(mBuffer + mBufLen, bytes, take);
        mBufLen += take;
        offset += take;
        if (mBufLen == 64U)
        {
            transform(mBuffer);
            mBufLen = 0U;
        }
    }
    while (offset + 64U <= len)
    {
        transform(bytes + offset);
        offset += 64U;
    }
    if (offset < len)
    {
        size_t const rem = len - offset;
        std::memcpy(mBuffer, bytes + offset, rem);
        mBufLen = rem;
    }
}

std::array<uint8_t, 32U> Sha256Hasher::finalize() noexcept
{
    uint8_t pad[64U]{};
    pad[0U] = 0x80U;
    size_t const padLen = (mBufLen < 56U) ? (56U - mBufLen) : (120U - mBufLen);
    uint64_t const totalBits = mBitCount;
    // Append padding without mutating totalBits.
    size_t offset = 0U;
    while (offset < padLen)
    {
        size_t const chunk = std::min(64U - mBufLen, padLen - offset);
        std::memcpy(mBuffer + mBufLen, pad + offset, chunk);
        mBufLen += chunk;
        offset += chunk;
        if (mBufLen == 64U)
        {
            transform(mBuffer);
            mBufLen = 0U;
        }
    }
    for (size_t i = 0U; i < 8U; ++i)
    {
        mBuffer[56U + i] = static_cast<uint8_t>((totalBits >> (56U - i * 8U)) & 0xFFU);
    }
    transform(mBuffer);
    mBufLen = 0U;

    std::array<uint8_t, 32U> digest{};
    for (size_t i = 0U; i < 8U; ++i)
    {
        digest[i * 4U] = static_cast<uint8_t>((mState[i] >> 24U) & 0xFFU);
        digest[i * 4U + 1U] = static_cast<uint8_t>((mState[i] >> 16U) & 0xFFU);
        digest[i * 4U + 2U] = static_cast<uint8_t>((mState[i] >> 8U) & 0xFFU);
        digest[i * 4U + 3U] = static_cast<uint8_t>(mState[i] & 0xFFU);
    }
    return digest;
}

std::array<uint8_t, 32U> sha256(std::string_view data) noexcept
{
    Sha256Hasher hasher;
    hasher.update(data);
    return hasher.finalize();
}

std::array<uint8_t, 32U> hmacSha256(std::string_view key, std::string_view data) noexcept
{
    uint8_t keyBlock[64U]{};
    if (key.size() > 64U)
    {
        auto const hashed = sha256(key);
        std::memcpy(keyBlock, hashed.data(), hashed.size());
    }
    else if (!key.empty())
    {
        std::memcpy(keyBlock, key.data(), key.size());
    }

    uint8_t ipad[64U];
    uint8_t opad[64U];
    for (size_t i = 0U; i < 64U; ++i)
    {
        ipad[i] = keyBlock[i] ^ 0x36U;
        opad[i] = keyBlock[i] ^ 0x5CU;
    }

    Sha256Hasher inner;
    inner.update(ipad, 64U);
    inner.update(data);
    auto const innerDigest = inner.finalize();

    Sha256Hasher outer;
    outer.update(opad, 64U);
    outer.update(innerDigest.data(), innerDigest.size());
    return outer.finalize();
}

bool constantTimeEqual(std::string_view a, std::string_view b) noexcept
{
    if (a.size() != b.size())
    {
        return false;
    }
    uint8_t volatile diff = 0U;
    for (size_t i = 0U; i < a.size(); ++i)
    {
        diff = static_cast<uint8_t>(diff | (static_cast<uint8_t>(a[i]) ^ static_cast<uint8_t>(b[i])));
    }
    return diff == 0U;
}

pbv1::SignedHandoff signHandoff(pbv1::KvHandoff const& handoff, std::string_view key, std::string_view keyId)
{
    std::string raw;
    handoff.SerializeToString(&raw);
    pbv1::SignedHandoff out;
    out.set_handoff_bytes(raw);
    if (!key.empty())
    {
        std::string const macInput = buildSignedHandoffMacInput(keyId, raw);
        auto const mac = hmacSha256(key, macInput);
        out.set_mac(reinterpret_cast<char const*>(mac.data()), mac.size());
        out.set_key_id(keyId.data(), keyId.size());
    }
    return out;
}

UnpackHandoffResult verifyAndUnpackHandoff(
    pbv1::SignedHandoff const& signedHandoff, HmacKeyMap const& keys, bool requireSignature, uint32_t maxHandoffBytes)
{
    UnpackHandoffResult res{};
    if (maxHandoffBytes > 0U && signedHandoff.ByteSizeLong() > maxHandoffBytes)
    {
        res.errorCode = pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG;
        res.field = "disagg.handoff";
        res.message = "SignedHandoff exceeds Capabilities.disagg.max_handoff_bytes";
        return res;
    }
    if (signedHandoff.handoff_bytes().empty())
    {
        res.errorCode = pbv1::ERROR_CODE_HANDOFF_INVALID;
        res.field = "disagg.handoff";
        res.message = "SignedHandoff.handoff_bytes must not be empty";
        return res;
    }
    if (auto err
        = verifyHmacSha256Envelope("SignedHandoff", signedHandoff.key_id(), signedHandoff.mac(), keys, requireSignature,
            [&]() { return buildSignedHandoffMacInput(signedHandoff.key_id(), signedHandoff.handoff_bytes()); }))
    {
        res.errorCode = pbv1::ERROR_CODE_HANDOFF_INVALID;
        res.field = "disagg.handoff";
        res.message = std::move(*err);
        return res;
    }
    if (!res.handoff.ParseFromString(signedHandoff.handoff_bytes()))
    {
        res.errorCode = pbv1::ERROR_CODE_HANDOFF_INVALID;
        res.field = "disagg.handoff";
        res.message = "Malformed KvHandoff protobuf payload";
        return res;
    }
    res.ok = true;
    res.errorCode = pbv1::ERROR_CODE_UNSPECIFIED;
    res.field.clear();
    return res;
}

pbv1::RendezvousTicket signRendezvousTicket(pbv1::RendezvousTicket ticket, std::string_view key, std::string_view keyId)
{
    if (key.empty())
    {
        ticket.clear_key_id();
        ticket.clear_mac();
        return ticket;
    }
    ticket.set_key_id(keyId.data(), keyId.size());
    std::string const macInput = buildRendezvousTicketMacInput(ticket);
    auto const mac = hmacSha256(key, macInput);
    ticket.set_mac(reinterpret_cast<char const*>(mac.data()), mac.size());
    return ticket;
}

DisaggValidationResult verifyRendezvousTicket(pbv1::RendezvousTicket const& ticket, HmacKeyMap const& keys,
    bool requireSignature, uint64_t nowUnixMs, uint64_t maxClockSkewMs)
{
    DisaggValidationResult res{};
    res.errorCode = pbv1::ERROR_CODE_HANDOFF_INVALID;
    res.field = "disagg.handoff.rendezvous_ticket";
    if (ticket.ctx_instance_id().empty() || ticket.transfer_backend().empty() || ticket.endpoint().empty())
    {
        res.message = "RendezvousTicket missing required ctx_instance_id, transfer_backend, or endpoint";
        return res;
    }
    if (ticket.ttl_ms() == 0U || ticket.issued_at_unix_ms() == 0U)
    {
        res.message = "RendezvousTicket requires positive issued_at_unix_ms and ttl_ms";
        return res;
    }
    if (auto err = verifyHmacSha256Envelope("RendezvousTicket", ticket.key_id(), ticket.mac(), keys, requireSignature,
            [&]() { return buildRendezvousTicketMacInput(ticket); }))
    {
        res.message = std::move(*err);
        return res;
    }
    uint64_t const effectiveNowMs = (nowUnixMs > 0U) ? nowUnixMs : currentUnixMs();
    uint64_t const issued = ticket.issued_at_unix_ms();
    uint64_t const maxFuture = (effectiveNowMs <= std::numeric_limits<uint64_t>::max() - maxClockSkewMs)
        ? (effectiveNowMs + maxClockSkewMs)
        : std::numeric_limits<uint64_t>::max();
    if (issued > maxFuture)
    {
        res.message = "RendezvousTicket issued_at_unix_ms exceeds clock skew bound";
        return res;
    }
    uint64_t const validSpan = static_cast<uint64_t>(ticket.ttl_ms()) + maxClockSkewMs;
    uint64_t const expiry = (issued <= std::numeric_limits<uint64_t>::max() - validSpan)
        ? (issued + validSpan)
        : std::numeric_limits<uint64_t>::max();
    if (effectiveNowMs > expiry)
    {
        res.message = "RendezvousTicket has expired";
        return res;
    }
    res.ok = true;
    res.errorCode = pbv1::ERROR_CODE_UNSPECIFIED;
    res.field.clear();
    return res;
}

std::string computeRequestDigestV1(pbv1::Request const& request)
{
    std::string buf;
    buf.reserve(request.prompt_tokens().size() * 4U + 128U);
    constexpr std::string_view kDigestDomain{"trtllm.engine.v1.RequestDigest.v1\0", 34U};
    buf.append(kDigestDomain.data(), kDigestDomain.size());
    auto const& promptTokens = request.prompt_tokens();
    appendU32Le(buf, static_cast<uint32_t>(promptTokens.size()));
    for (int i = 0; i < promptTokens.size(); ++i)
    {
        appendI32Le(buf, promptTokens.Get(i));
    }
    bool const hasStop = request.has_stop();
    appendU8(buf, (hasStop && request.stop().has_end_id()) ? 1U : 0U);
    appendI32Le(buf, (hasStop && request.stop().has_end_id()) ? request.stop().end_id() : 0);
    appendU8(buf, (hasStop && request.stop().has_pad_id()) ? 1U : 0U);
    appendI32Le(buf, (hasStop && request.stop().has_pad_id()) ? request.stop().pad_id() : 0);
    appendU8(buf, (hasStop && request.stop().ignore_eos()) ? 1U : 0U);
    bool const hasSampling = request.has_sampling();
    appendU32Le(buf, hasSampling ? request.sampling().beam_width() : 0U);
    appendU8(buf, (hasSampling && request.sampling().has_temperature()) ? 1U : 0U);
    appendF32Le(buf, (hasSampling && request.sampling().has_temperature()) ? request.sampling().temperature() : 0.0F);
    appendU8(buf, (hasSampling && request.sampling().has_top_k()) ? 1U : 0U);
    appendU32Le(buf, (hasSampling && request.sampling().has_top_k()) ? request.sampling().top_k() : 0U);
    appendU8(buf, (hasSampling && request.sampling().has_top_p()) ? 1U : 0U);
    appendF32Le(buf, (hasSampling && request.sampling().has_top_p()) ? request.sampling().top_p() : 0.0F);
    appendU8(buf, (hasSampling && request.sampling().has_seed()) ? 1U : 0U);
    appendU64Le(buf, (hasSampling && request.sampling().has_seed()) ? request.sampling().seed() : 0ULL);
    auto const digest = sha256(buf);
    return std::string(reinterpret_cast<char const*>(digest.data()), digest.size());
}

namespace
{

DisaggValidationResult makeDisaggError(
    pbv1::ErrorCode code, std::string field, std::string message, pbv1::RetryScope retryScope = pbv1::RETRY_SCOPE_NONE)
{
    return DisaggValidationResult{.ok = false,
        .errorCode = code,
        .retryScope = retryScope,
        .field = std::move(field),
        .message = std::move(message),
        .handoff = std::nullopt};
}

bool isGenFirstSubsetClean(pbv1::KvHandoff const& kv) noexcept
{
    return !kv.has_ctx_engine_request_id() && kv.opaque_state().empty() && kv.first_gen_tokens().empty()
        && kv.first_gen_logprobs().empty() && kv.first_gen_logits().empty() && kv.draft_tokens().empty()
        && !kv.has_remote_tail_start() && !kv.has_multimodal() && kv.request_digest().empty()
        && kv.engine_state().empty() && kv.expires_after_ms() == 0U && !kv.has_expanded_prompt_tokens()
        && !kv.has_effective_max_tokens() && kv.digest_version() == 0U;
}

bool asciiContainsInsensitive(std::string_view haystack, std::string_view needle) noexcept
{
    if (needle.empty() || haystack.size() < needle.size())
    {
        return false;
    }
    auto const toLower
        = [](unsigned char c) noexcept -> unsigned char { return static_cast<unsigned char>(std::tolower(c)); };
    auto const it = std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(),
        [&](char a, char b) noexcept
        { return toLower(static_cast<unsigned char>(a)) == toLower(static_cast<unsigned char>(b)); });
    return it != haystack.end();
}

uint32_t effectiveBeamWidth(pbv1::Request const& request)
{
    if (!request.has_sampling())
    {
        return 1U;
    }
    auto const& s = request.sampling();
    uint32_t width = (s.beam_width() > 0U) ? s.beam_width() : 1U;
    auto const& arr = s.beam_width_array();
    // Explicit index loop avoids protobuf RepeatedField iterator symbols leaking from the leaf .so.
    for (int i = 0; i < arr.size(); ++i)
    {
        width = std::max(width, arr.Get(i));
    }
    return width;
}

std::optional<DisaggValidationResult> validateDisaggCommon(pbv1::Request const& request, pbv1::Capabilities const& caps)
{
    pbv1::Phase const phase = request.phase();
    if (phase == pbv1::PHASE_AGGREGATED)
    {
        if (request.has_disagg())
        {
            return makeDisaggError(
                pbv1::ERROR_CODE_INVALID_ARGUMENT, "disagg", "Request.disagg must not be set for PHASE_AGGREGATED");
        }
        return DisaggValidationResult{.ok = true};
    }

    if (!caps.has_disagg() || caps.disagg().transfer_backend().empty())
    {
        return makeDisaggError(
            pbv1::ERROR_CODE_DISAGG_UNAVAILABLE, "phase", "Disaggregated serving is not enabled on this engine");
    }
    auto const& dc = caps.disagg();
    if (!containsRepeated(dc.phases(), static_cast<int>(phase)))
    {
        return makeDisaggError(
            pbv1::ERROR_CODE_PHASE_NOT_SUPPORTED, "phase", "Requested disagg phase is not supported by this engine");
    }
    if (!request.has_disagg())
    {
        return makeDisaggError(
            pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg", "Disaggregated request requires Request.disagg");
    }

    auto const& dr = request.disagg();
    uint32_t const numSeqs = request.has_sampling() ? request.sampling().num_sequences() : 1U;
    if (numSeqs > 1U)
    {
        return makeDisaggError(pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG, "sampling.num_sequences",
            "Disaggregated serving does not support n > 1");
    }
    uint32_t const beamWidth = effectiveBeamWidth(request);
    uint32_t const maxDisaggBeam = (dc.max_beam_width() > 0U) ? dc.max_beam_width() : 1U;
    if (beamWidth > maxDisaggBeam)
    {
        return makeDisaggError(pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG, "sampling.beam_width",
            "Requested beam_width exceeds Capabilities.disagg.max_beam_width");
    }
    if (request.has_mm() && request.mm().mode() != pbv1::MULTIMODAL_MODE_NONE && !dc.multimodal_pd())
    {
        return makeDisaggError(pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG, "mm",
            "Multimodal disaggregated serving is not enabled on this engine");
    }

    pbv1::ScheduleStyle const style = dr.schedule_style();
    if (style == pbv1::SCHEDULE_STYLE_UNSPECIFIED)
    {
        if (phase == pbv1::PHASE_CONTEXT_ONLY || dr.has_handoff())
        {
            return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.schedule_style",
                "Disaggregated request requires CONTEXT_FIRST or GENERATION_FIRST schedule_style");
        }
    }
    else
    {
        if (style != pbv1::SCHEDULE_STYLE_CONTEXT_FIRST && style != pbv1::SCHEDULE_STYLE_GENERATION_FIRST)
        {
            return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.schedule_style",
                "Disaggregated request requires CONTEXT_FIRST or GENERATION_FIRST schedule_style");
        }
        if (!dc.schedule_styles().empty() && !containsRepeated(dc.schedule_styles(), static_cast<int>(style)))
        {
            return makeDisaggError(pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG, "disagg.schedule_style",
                "Requested disagg schedule_style is not supported by this engine");
        }
    }

    if (phase == pbv1::PHASE_CONTEXT_ONLY)
    {
        if (dr.has_handoff())
        {
            return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff",
                "PHASE_CONTEXT_ONLY request must not carry disagg.handoff");
        }
        if (dr.prompt_tail_omitted_tokens() > 0U)
        {
            return makeDisaggError(pbv1::ERROR_CODE_INVALID_ARGUMENT, "disagg.prompt_tail_omitted_tokens",
                "disagg.prompt_tail_omitted_tokens is only valid for PHASE_GENERATION_ONLY");
        }
        if (style == pbv1::SCHEDULE_STYLE_GENERATION_FIRST && (!dr.has_request_id() || dr.request_id() == 0U))
        {
            return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.request_id",
                "GENERATION_FIRST context request requires explicit non-zero disagg.request_id");
        }
        return DisaggValidationResult{.ok = true};
    }
    return std::nullopt;
}

DisaggValidationResult validateGenerationFirst(pbv1::KvHandoff const& kv, pbv1::DisaggCapabilities const& dc,
    HmacKeyMap const& keys, uint32_t beamWidth, bool requireSig, uint64_t nowUnixMs, uint64_t maxClockSkewMs)
{
    if (!isGenFirstSubsetClean(kv))
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff",
            "GENERATION_FIRST rendezvous subset carries non-subset KvHandoff fields");
    }
    if (!kv.has_rendezvous_ticket())
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff.rendezvous_ticket",
            "GENERATION_FIRST rendezvous subset requires rendezvous_ticket");
    }
    if (beamWidth > 1U && !dc.gen_first_first_token_logprobs())
    {
        return makeDisaggError(pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG, "sampling.beam_width",
            "GENERATION_FIRST with beam_width > 1 requires gen_first_first_token_logprobs capability");
    }
    auto const& ticket = kv.rendezvous_ticket();
    if ((requireSig || !ticket.mac().empty()) && !ticket.key_id().empty()
        && !isKeyIdAllowed(ticket.key_id(), dc.integrity().key_ids()))
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff.rendezvous_ticket",
            "RendezvousTicket key_id is not in Capabilities.disagg.integrity.key_ids");
    }
    auto ticketRes = verifyRendezvousTicket(ticket, keys, requireSig, nowUnixMs, maxClockSkewMs);
    if (!ticketRes.ok)
    {
        return ticketRes;
    }
    if (ticket.ctx_instance_id() != kv.ctx_instance_id() || ticket.transfer_backend() != kv.transfer_backend()
        || ticket.endpoint() != kv.ctx_endpoint() || kv.has_ctx_dp_rank() != ticket.has_attention_dp_rank()
        || (kv.has_ctx_dp_rank() && kv.ctx_dp_rank() != ticket.attention_dp_rank()))
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff.rendezvous_ticket",
            "RendezvousTicket fields do not match KvHandoff routing metadata");
    }
    return DisaggValidationResult{.ok = true};
}

DisaggValidationResult validateContextFirst(pbv1::Request const& request, pbv1::KvHandoff const& kv,
    pbv1::Capabilities const& caps, pbv1::DisaggCapabilities const& dc)
{
    if (!kv.first_gen_logits().empty() && !dc.first_gen_logits())
    {
        return makeDisaggError(pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG, "disagg.handoff.first_gen_logits",
            "first_gen_logits is not supported by this generation engine");
    }
    if (kv.has_remote_tail_start() && !dc.remote_tail())
    {
        return makeDisaggError(pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG, "disagg.handoff.remote_tail_start",
            "remote_tail is not supported by this generation engine");
    }
    if (kv.has_multimodal() && !dc.multimodal_pd())
    {
        return makeDisaggError(pbv1::ERROR_CODE_UNSUPPORTED_IN_DISAGG, "disagg.handoff.multimodal",
            "multimodal_pd is not supported by this generation engine");
    }
    if (kv.has_effective_max_tokens() && caps.model().max_seq_len() > 0U)
    {
        uint64_t const promptLen = kv.has_expanded_prompt_tokens()
            ? static_cast<uint64_t>(kv.expanded_prompt_tokens().tokens().size())
            : static_cast<uint64_t>(request.prompt_tokens().size());
        if (promptLen + kv.effective_max_tokens().value() > caps.model().max_seq_len())
        {
            return makeDisaggError(pbv1::ERROR_CODE_PEER_INCOMPATIBLE, "stop.max_tokens",
                "KvHandoff.effective_max_tokens exceeds local max_seq_len");
        }
    }

    bool const hasDigestVersion = (kv.digest_version() > 0U);
    bool const hasRequestDigest = !kv.request_digest().empty();
    if (hasDigestVersion != hasRequestDigest)
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID,
            hasDigestVersion ? "disagg.handoff.request_digest" : "disagg.handoff.digest_version",
            "KvHandoff.request_digest and digest_version must either both be set or both be omitted");
    }
    if (!dc.digest_versions().empty() && !hasDigestVersion)
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff.digest_version",
            "CONTEXT_FIRST handoff requires request_digest and digest_version when digest_versions is configured");
    }
    if (hasDigestVersion)
    {
        if (!dc.digest_versions().empty() && !containsRepeated(dc.digest_versions(), kv.digest_version()))
        {
            return makeDisaggError(pbv1::ERROR_CODE_PEER_INCOMPATIBLE, "disagg.handoff.digest_version",
                "Unsupported KvHandoff.digest_version");
        }
        if (kv.digest_version() != 1U)
        {
            return makeDisaggError(pbv1::ERROR_CODE_PEER_INCOMPATIBLE, "disagg.handoff.digest_version",
                "Only digest_version 1 is implemented");
        }
        if (kv.request_digest().size() != 32U)
        {
            return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff.request_digest",
                "KvHandoff.request_digest must be 32 bytes");
        }
        std::string const expectedDigest = computeRequestDigestV1(request);
        if (!constantTimeEqual(expectedDigest, kv.request_digest()))
        {
            return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff.request_digest",
                "KvHandoff.request_digest mismatch against generation request");
        }
    }
    return DisaggValidationResult{.ok = true};
}

} // namespace

DisaggValidationResult validateDisaggRequest(pbv1::Request const& request, pbv1::Capabilities const& caps,
    HmacKeyMap const& keys, uint64_t nowUnixMs, uint64_t maxClockSkewMs)
{
    if (auto commonRes = validateDisaggCommon(request, caps))
    {
        return std::move(*commonRes);
    }

    auto const& dc = caps.disagg();
    auto const& dr = request.disagg();
    pbv1::ScheduleStyle const style = dr.schedule_style();
    uint32_t const beamWidth = effectiveBeamWidth(request);

    // PHASE_GENERATION_ONLY
    if (!dr.has_handoff())
    {
        if (dc.benchmark_gen_only())
        {
            return DisaggValidationResult{.ok = true};
        }
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff",
            "PHASE_GENERATION_ONLY request requires disagg.handoff");
    }

    pbv1::IntegrityScheme const scheme = dc.integrity().scheme();
    if (scheme != pbv1::INTEGRITY_SCHEME_NONE && scheme != pbv1::INTEGRITY_SCHEME_HMAC_SHA256)
    {
        return makeDisaggError(
            pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff", "Unsupported Capabilities.disagg.integrity.scheme");
    }
    if (scheme == pbv1::INTEGRITY_SCHEME_HMAC_SHA256 && keys.empty())
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff",
            "HMAC-SHA256 integrity is enabled but no HMAC verification keys are configured");
    }
    bool const requireSig = (scheme == pbv1::INTEGRITY_SCHEME_HMAC_SHA256) || !keys.empty();
    bool const isGenFirst = (style == pbv1::SCHEDULE_STYLE_GENERATION_FIRST);
    if (isGenFirst && (!dr.handoff().mac().empty() || !dr.handoff().key_id().empty()))
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff",
            "GENERATION_FIRST rendezvous subset must have empty SignedHandoff mac and key_id");
    }
    if (!isGenFirst && (requireSig || !dr.handoff().mac().empty()) && !dr.handoff().key_id().empty()
        && !isKeyIdAllowed(dr.handoff().key_id(), dc.integrity().key_ids()))
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff",
            "SignedHandoff key_id is not in Capabilities.disagg.integrity.key_ids");
    }

    UnpackHandoffResult unpacked
        = verifyAndUnpackHandoff(dr.handoff(), keys, !isGenFirst && requireSig, dc.max_handoff_bytes());
    if (!unpacked.ok)
    {
        return makeDisaggError(unpacked.errorCode, std::move(unpacked.field), std::move(unpacked.message));
    }
    auto const& kv = unpacked.handoff;
    if (kv.ctx_instance_id().empty() || kv.transfer_backend().empty())
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff",
            "KvHandoff missing required ctx_instance_id or transfer_backend");
    }
    if (kv.ctx_endpoint().empty() && kv.opaque_state().empty())
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.handoff",
            "KvHandoff requires at least one of ctx_endpoint or opaque_state to be non-empty");
    }
    if (kv.schedule_style() != style)
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.schedule_style",
            "KvHandoff.schedule_style does not match Request.disagg.schedule_style");
    }
    if (dr.has_request_id() && dr.request_id() != kv.disagg_request_id())
    {
        return makeDisaggError(pbv1::ERROR_CODE_HANDOFF_INVALID, "disagg.request_id",
            "Request.disagg.request_id does not match KvHandoff.disagg_request_id");
    }
    if (kv.transfer_backend() != dc.transfer_backend())
    {
        return makeDisaggError(pbv1::ERROR_CODE_PEER_INCOMPATIBLE, "disagg.handoff.transfer_backend",
            "KvHandoff.transfer_backend is incompatible with local engine transfer backend");
    }

    DisaggValidationResult phaseRes = isGenFirst
        ? validateGenerationFirst(kv, dc, keys, beamWidth, requireSig, nowUnixMs, maxClockSkewMs)
        : validateContextFirst(request, kv, caps, dc);
    if (!phaseRes.ok)
    {
        return phaseRes;
    }
    return DisaggValidationResult{.ok = true, .handoff = std::move(unpacked.handoff)};
}

pbv1::ErrorCode classifyDisaggRuntimeError(std::string_view errorMessage) noexcept
{
    if (asciiContainsInsensitive(errorMessage, "timeout") || asciiContainsInsensitive(errorMessage, "timed out")
        || asciiContainsInsensitive(errorMessage, "watchdog"))
    {
        return pbv1::ERROR_CODE_KV_TRANSFER_TIMEOUT;
    }
    if (asciiContainsInsensitive(errorMessage, "handoff not found") || asciiContainsInsensitive(errorMessage, "expired")
        || asciiContainsInsensitive(errorMessage, "already consumed"))
    {
        return pbv1::ERROR_CODE_HANDOFF_NOT_FOUND;
    }
    if (asciiContainsInsensitive(errorMessage, "unreachable")
        || asciiContainsInsensitive(errorMessage, "connection refused")
        || asciiContainsInsensitive(errorMessage, "peer connect"))
    {
        return pbv1::ERROR_CODE_PEER_UNREACHABLE;
    }
    if (asciiContainsInsensitive(errorMessage, "kv transfer")
        || asciiContainsInsensitive(errorMessage, "kv cache transfer")
        || asciiContainsInsensitive(errorMessage, "transceiver") || asciiContainsInsensitive(errorMessage, "nixl")
        || asciiContainsInsensitive(errorMessage, "ucx"))
    {
        return pbv1::ERROR_CODE_KV_TRANSFER_FAILED;
    }
    return pbv1::ERROR_CODE_INTERNAL;
}

} // namespace tensorrt_llm::executor::direct_grpc
