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

#include "tensorrt_llm/common/packageLocation.h"

#include <cstdio>
#include <exception>
#include <string>

extern "C"
{

    int probeGetLoadedLibraryPath(char* outBuffer, std::size_t outSize)
    {
        auto const loadedPath = tensorrt_llm::common::getLoadedLibraryPath();
        std::string const text = loadedPath.has_value() ? loadedPath->string() : std::string{};
        if (outBuffer != nullptr && outSize > 0U)
        {
            std::snprintf(outBuffer, outSize, "%s", text.c_str());
        }
        return loadedPath.has_value() ? 1 : 0;
    }

    int probeResolvePackageLocation(char* outBuffer, std::size_t outSize)
    {
        auto const result = tensorrt_llm::common::resolveTensorrtLlmPackageLocation();
        std::string const text = result.found() ? result.packageDir.string() : result.detail;
        if (outBuffer != nullptr && outSize > 0U)
        {
            std::snprintf(outBuffer, outSize, "%s", text.c_str());
        }
        return result.found() ? 1 : 0;
    }

    int probeResolveDeepGemmIncludeDirs(int useNvcc, char* outBuffer, std::size_t outSize)
    {
        static tensorrt_llm::common::JitIncludeDirsResult sLastResult;
        auto const pkg = tensorrt_llm::common::resolveTensorrtLlmPackageLocation();
        auto result = tensorrt_llm::common::resolveDeepGemmIncludeDirs(pkg, useNvcc != 0);
        if (result.found())
        {
            sLastResult = result;
        }
        std::string text;
        if (result.found())
        {
            for (std::size_t idx = 0; idx < result.includeDirs.size(); ++idx)
            {
                if (idx > 0U)
                {
                    text += '\n';
                }
                text += result.includeDirs[idx].string();
            }
        }
        else
        {
            text = result.errorDetail;
        }
        if (outBuffer != nullptr && outSize > 0U)
        {
            std::snprintf(outBuffer, outSize, "%s", text.c_str());
        }
        return result.found() ? 1 : 0;
    }

    int probeGetFmhaExecPath(char const* buildRelPath, char const* buildAbsDir, char* outBuffer, std::size_t outSize)
    {
        try
        {
            std::string const& execPath = tensorrt_llm::common::getFmhaExecPath(
                buildRelPath != nullptr ? std::string(buildRelPath) : std::string{},
                buildAbsDir != nullptr ? std::string(buildAbsDir) : std::string{});
            if (outBuffer != nullptr && outSize > 0U)
            {
                std::snprintf(outBuffer, outSize, "%s", execPath.c_str());
            }
            return 1;
        }
        catch (std::exception const& err)
        {
            if (outBuffer != nullptr && outSize > 0U)
            {
                std::snprintf(outBuffer, outSize, "%s", err.what());
            }
            return 0;
        }
    }

} // extern "C"
