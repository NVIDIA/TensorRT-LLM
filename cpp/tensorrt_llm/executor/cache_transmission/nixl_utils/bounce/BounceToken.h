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

#include <array>
#include <cstdint>

namespace tensorrt_llm::executor::kv_cache::bounce
{

using TokenBytes = std::array<std::uint8_t, 16>;

//! Fill `bytes` from the operating system's CSPRNG. Throws if the system cannot supply random bytes.
void fillRandom(TokenBytes& bytes);

//! Compares every byte, so the time taken does not reveal how much of a forged token matches.
[[nodiscard]] bool equalInConstantTime(TokenBytes const& lhs, TokenBytes const& rhs) noexcept;

//! 16 random bytes that authorize a bounce control message. `Kind` makes each kind of token its own
//! type, so a call site cannot pass one kind where the other is expected.
template <typename Kind>
struct BounceToken
{
    TokenBytes bytes{};

    //! A fresh token from the operating system's CSPRNG.
    [[nodiscard]] static BounceToken random()
    {
        BounceToken token;
        fillRandom(token.bytes);
        return token;
    }

    //! Constant time (see equalInConstantTime).
    [[nodiscard]] friend bool operator==(BounceToken const& lhs, BounceToken const& rhs) noexcept
    {
        return equalInConstantTime(lhs.bytes, rhs.bytes);
    }
};

//! Every agent has a receive token, which it advertises only in its capability handshake. A message to
//! the agent's receiver role (WANT, DATA, cancel) must carry it.
using ReceiveToken = BounceToken<struct ReceiveTokenKind>;

//! Every request has its own request token, drawn by its sender. Every message of the request carries
//! it, in both directions. See BounceMsgHeader.
using RequestToken = BounceToken<struct RequestTokenKind>;

} // namespace tensorrt_llm::executor::kv_cache::bounce
