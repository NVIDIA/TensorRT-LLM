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

#include "tensorrt_llm/common/config.h"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

TRTLLM_NAMESPACE_BEGIN

namespace common
{

//! \brief Resolved TensorRT-LLM package directory metadata.
struct PackageLocationResult
{
    std::filesystem::path packageDir;
    std::filesystem::path parentDir;
    bool isEditable{false};
    std::string detail;

    //! \brief Returns true when a package directory was resolved.
    [[nodiscard]] bool found() const noexcept
    {
        return !packageDir.empty();
    }
};

//! \brief Resolved DeepGEMM JIT include directories or an error description.
struct JitIncludeDirsResult
{
    std::vector<std::filesystem::path> includeDirs;
    std::string errorDetail;

    //! \brief Returns true when at least one usable include directory was found.
    [[nodiscard]] bool found() const noexcept
    {
        return !includeDirs.empty();
    }
};

//! \brief Resolved TRTLLM-Gen FMHA exec path or an error description.
struct FmhaExecPathResult
{
    std::string execPath;
    std::string errorDetail;

    //! \brief Returns true when a valid FMHA header directory was found.
    [[nodiscard]] bool found() const noexcept
    {
        return !execPath.empty();
    }
};

//! \brief Returns the load-time path of the binary containing this helper (cached once at load time; returns
//! std::nullopt on ordinary lookup failure).
[[nodiscard]] std::optional<std::filesystem::path> getLoadedLibraryPath();

//! \brief Infers the enclosing tensorrt_llm package directory from a loaded module path (stateless; does not spawn
//! pip).
[[nodiscard]] PackageLocationResult findPackageLocationFromModulePath(std::filesystem::path const& modulePath);

//! \brief Parses `pip show tensorrt_llm` output into a PackageLocationResult (stateless).
[[nodiscard]] PackageLocationResult parsePipShowOutput(std::string const& output);

//! \brief Resolves the tensorrt_llm package directory from the loaded library, falling back to `pip show` only if
//! needed (uncached).
[[nodiscard]] PackageLocationResult resolveTensorrtLlmPackageLocation();

//! \brief Resolves DeepGEMM JIT include directories for the given package location (stateless).
[[nodiscard]] JitIncludeDirsResult resolveDeepGemmIncludeDirs(
    PackageLocationResult const& packageLocation, bool useNvcc);

//! \brief Resolves the FMHA NVRTC header directory and returns `<dir>/numb` (stateless).
[[nodiscard]] FmhaExecPathResult resolveFmhaExecPath(
    PackageLocationResult const& packageLocation, std::string_view buildRelPath, std::string_view buildAbsDir = {});

//! \brief Returns the validated FMHA exec path, caching the first successful resolution thread-safely and retrying
//! after failure; throws on missing headers.
[[nodiscard]] std::string const& getFmhaExecPath(std::string_view buildRelPath, std::string_view buildAbsDir = {});

} // namespace common

TRTLLM_NAMESPACE_END
