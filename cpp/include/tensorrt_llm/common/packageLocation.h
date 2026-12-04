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

struct PackageLocationResult
{
    std::filesystem::path packageDir;
    std::filesystem::path parentDir;
    bool isEditable{false};
    std::string detail;

    [[nodiscard]] bool found() const noexcept
    {
        return !packageDir.empty();
    }
};

struct JitIncludeDirsResult
{
    std::vector<std::filesystem::path> includeDirs;
    std::string errorDetail;

    [[nodiscard]] bool found() const noexcept
    {
        return !includeDirs.empty();
    }
};

struct FmhaExecPathResult
{
    std::string execPath;
    std::string errorDetail;

    [[nodiscard]] bool found() const noexcept
    {
        return !execPath.empty();
    }
};

[[nodiscard]] std::optional<std::filesystem::path> getLoadedLibraryPath();

[[nodiscard]] PackageLocationResult findPackageLocationFromModulePath(std::filesystem::path const& modulePath);

[[nodiscard]] PackageLocationResult parsePipShowOutput(std::string const& output);

[[nodiscard]] PackageLocationResult resolveTensorrtLlmPackageLocation();

[[nodiscard]] JitIncludeDirsResult resolveDeepGemmIncludeDirs(
    PackageLocationResult const& packageLocation, bool useNvcc);

[[nodiscard]] FmhaExecPathResult resolveFmhaExecPath(
    PackageLocationResult const& packageLocation, std::string_view buildRelPath, std::string_view buildAbsDir = {});

[[nodiscard]] std::string const& getFmhaExecPath(std::string_view buildRelPath, std::string_view buildAbsDir = {});

} // namespace common

TRTLLM_NAMESPACE_END
