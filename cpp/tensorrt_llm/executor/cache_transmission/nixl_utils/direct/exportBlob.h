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
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct
{

//! How a peer obtains the shareable handle of an exported chunk.
enum class HandleType : std::uint32_t
{
    //! CU_MEM_HANDLE_TYPE_FABRIC: the 64-byte handle is in the export itself.
    kFabric = 1,
    //! CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: the peer fetches a file descriptor per chunk from the exporter's
    //! handle server (same host, same user, same network namespace).
    kPosixFd = 2,
};

[[nodiscard]] char const* handleTypeName(HandleType type) noexcept;

constexpr std::size_t kFabricHandleBytes = 64;
using FabricHandle = std::array<std::uint8_t, kFabricHandleBytes>;

//! One physical allocation behind an exported region, at its address in the exporting process.
struct ExportedChunk
{
    std::uint64_t base{0};
    std::uint64_t size{0};
    //! FABRIC regions only.
    FabricHandle fabricHandle{};
};

//! One registered VRAM region [base, base + size). Its chunks are contiguous, cover the region, and may start
//! before it or end after it.
struct ExportedRegion
{
    std::uint64_t base{0};
    std::uint64_t size{0};
    //! Registration epoch: a process-wide counter taken when the region was registered. A region registered again
    //! at the same address, possibly on new physical memory, gets a new epoch. A registration never changes, so the
    //! exporter id and the epoch together identify the physical memory of a region.
    std::uint64_t epoch{0};
    HandleType handleType{HandleType::kFabric};
    std::vector<ExportedChunk> chunks;
};

//! What identifies the exporter and how to reach its handle server.
struct ExportHeader
{
    //! Random per exporting agent; no two exporters share it.
    std::uint64_t exporterId{0};
    std::array<std::uint8_t, 16> gpuUuid{};
    std::string pciBusId;
    std::string bootId;
    std::uint32_t uid{0};
    //! Name of the handle server in the abstract Unix socket namespace ("@name"). Empty when the export has no
    //! POSIX_FD region.
    std::string socketAddress;
};

struct PeerExport
{
    ExportHeader header;
    //! Strictly increasing by (base, size).
    std::vector<ExportedRegion> regions;
};

//! Serialize `exported`. The AgentDesc tag of the export section names this format: a new format gets a new tag.
[[nodiscard]] std::string encodeExport(PeerExport const& exported);

//! Parse an export. Returns nullopt when the blob is malformed: the peer then has no export. A region of a handle
//! type this reader does not know is left out.
[[nodiscard]] std::optional<PeerExport> decodeExport(std::string_view blob);

} // namespace tensorrt_llm::executor::kv_cache::direct
