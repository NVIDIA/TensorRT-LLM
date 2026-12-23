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
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! How a peer gets the shareable handles of an exported region.
enum class HandleKind : std::uint32_t
{
    //! CU_MEM_HANDLE_TYPE_FABRIC: the export holds the 64-byte handle of each chunk.
    kFabric = 1,
    //! CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: the peer fetches a file descriptor for each chunk from the handle
    //! server of the exporter (see fdExchange.h).
    kPosixFd = 2,
};

[[nodiscard]] char const* handleKindName(HandleKind kind) noexcept;

using FabricHandle = std::array<std::uint8_t, 64>;

//! The size of a PCI bus id that cuDeviceGetPCIBusId writes, with its terminating NUL.
constexpr std::size_t kPciBusIdBytes = 32;

//! A random secret of each agent. Only the holders of its export know it. The POSIX_FD handle exchange uses its first
//! half to prove the client and its second half to prove the server (see fdExchange.h).
using ExportSecret = std::array<std::uint8_t, 32>;

//! One registered VRAM region [base, base + size). Chunk i lies at chunkBase + i * chunkSize. The first chunk holds
//! the first byte of the region and the last chunk holds the last byte.
struct ExportedRegion
{
    std::uint64_t base{0};
    std::uint64_t size{0};
    //! A new value at each registration, so a region that is registered again on new memory gets a new epoch.
    std::uint64_t epoch{0};
    HandleKind kind{HandleKind::kFabric};
    std::uint64_t chunkBase{0};
    std::uint64_t chunkSize{0};
    std::uint32_t chunkCount{0};
    //! One handle for each chunk of a kFabric region; empty for kPosixFd.
    std::vector<FabricHandle> fabricHandles;
};

//! What an agent exports to its peers in the AgentDesc section "DPCOPY01". The tag is the version of this format.
struct PeerExport
{
    //! Random for each agent. It also names the handle server of the agent.
    std::uint64_t exporterId{0};
    //! The PCI bus id of the exporting GPU, as cuDeviceGetPCIBusId writes it.
    std::string pciBusId;
    ExportSecret secret{};
    std::vector<ExportedRegion> regions;
};

[[nodiscard]] std::string encodeExport(PeerExport const& exported);

//! Parse the export of a peer. Returns nullopt when it is malformed.
[[nodiscard]] std::optional<PeerExport> decodeExport(std::string_view blob);

} // namespace tensorrt_llm::executor::kv_cache::direct
