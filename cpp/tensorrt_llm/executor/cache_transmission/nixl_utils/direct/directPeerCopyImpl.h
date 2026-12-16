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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/cudaDriverOps.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopy.h"

#include <chrono>
#include <memory>
#include <optional>
#include <string>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! The oldest CUDA driver that has cuMemcpyBatchAsync with the signature of the CUDA headers of this build: 12.8, or
//! 13.0 for the CUDA 13 signature.
#if CUDA_VERSION >= 13000
constexpr int kMinDriverVersion = 13000;
#else
constexpr int kMinDriverVersion = 12080;
#endif

//! Internal settings of DirectPeerCopy. Production uses the defaults; unit tests change them.
struct DirectPeerCopyOptions
{
    //! nullptr: the real driver.
    CudaDriverOps const* ops{nullptr};
    //! How long onDeregisterMemory waits for the copies that use the region.
    std::chrono::milliseconds deregisterTimeout{5000};
    //! How often the import thread looks for idle peers.
    std::chrono::milliseconds idleScanPeriod{1000};
    //! How often the reaper polls the copies in flight.
    std::chrono::milliseconds reaperPollInterval{2};
    //! Bound on each POSIX_FD fetch from the handle server of a peer.
    std::chrono::milliseconds fdFetchTimeout{5000};
    //! Replaces /proc/sys/kernel/random/boot_id.
    std::optional<std::string> bootId;
};

//! DirectPeerCopy::create with explicit internal settings.
[[nodiscard]] std::unique_ptr<DirectPeerCopy> createDirectPeerCopy(
    DirectPeerCopyConfig const& config, std::string agentName, int deviceId, DirectPeerCopyOptions const& options);

} // namespace tensorrt_llm::executor::kv_cache::direct
