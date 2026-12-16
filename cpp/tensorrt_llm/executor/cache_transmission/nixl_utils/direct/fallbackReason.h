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

#include <cstddef>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Why trySubmit handed a request back to bounce / NIXL. The names are part of the stats interface. kMalformedRequest:
//! the source and destination lists differ in count or in a length.
enum class FallbackReason
{
    kNone,
    kNotWrite,
    kNotVram,
    kSyncMessage,
    kMalformedRequest,
    kPeerUnknown,
    kPeerImporting,
    kPeerFailed,
    kPeerDisabled,
    kLocalNotRegistered,
    kRemoteNotMapped,
    kShuttingDown,
    kEnqueueFailed,
};

constexpr std::size_t kFallbackReasonCount = static_cast<std::size_t>(FallbackReason::kEnqueueFailed) + 1;

[[nodiscard]] constexpr char const* fallbackReasonName(FallbackReason reason) noexcept
{
    switch (reason)
    {
    case FallbackReason::kNone: return "none";
    case FallbackReason::kNotWrite: return "not_write";
    case FallbackReason::kNotVram: return "not_vram";
    case FallbackReason::kSyncMessage: return "sync_message";
    case FallbackReason::kMalformedRequest: return "malformed_request";
    case FallbackReason::kPeerUnknown: return "peer_unknown";
    case FallbackReason::kPeerImporting: return "peer_importing";
    case FallbackReason::kPeerFailed: return "peer_failed";
    case FallbackReason::kPeerDisabled: return "peer_disabled";
    case FallbackReason::kLocalNotRegistered: return "local_not_registered";
    case FallbackReason::kRemoteNotMapped: return "remote_not_mapped";
    case FallbackReason::kShuttingDown: return "shutting_down";
    case FallbackReason::kEnqueueFailed: return "enqueue_failed";
    }
    return "unknown";
}

} // namespace tensorrt_llm::executor::kv_cache::direct
