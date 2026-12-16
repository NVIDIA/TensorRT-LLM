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

#include <cstdint>
#include <map>
#include <string>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! Counters of one DirectPeerCopy, exposed through NixlTransferAgent for logs and tests.
struct DirectPeerCopyStats
{
    uint64_t smKernelSubmits{0};
    uint64_t smKernelBytes{0};
    uint64_t copyEngineSubmits{0};
    uint64_t copyEngineBytes{0};
    //! Requests handed back to bounce / NIXL, by reason (for example "peer_importing", "remote_not_mapped").
    std::map<std::string, uint64_t> fallbacks;
    //! Peers whose import failed, by reason: a CUDA error name (for example "CUDA_ERROR_NOT_PERMITTED") or a short
    //! name (for example "posix_fd_no_nvlink").
    std::map<std::string, uint64_t> importFailures;
    uint32_t mappedPeers{0};
    uint64_t mappedBytes{0};
    //! Retired mappings still waiting for their in-flight copies before they are unmapped.
    uint32_t pendingUnmaps{0};
};

} // namespace tensorrt_llm::executor::kv_cache::direct
