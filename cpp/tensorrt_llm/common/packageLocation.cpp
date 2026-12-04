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
#include "tensorrt_llm/common/assert.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string_view>
#include <system_error>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#if defined(__linux__)
#include <link.h>
#endif
#endif

TRTLLM_NAMESPACE_BEGIN

namespace common
{

namespace
{

void packageLocationModuleAnchor() noexcept {}

bool existsNoThrow(std::filesystem::path const& path) noexcept
{
    std::error_code errorCode;
    return std::filesystem::exists(path, errorCode) && !errorCode;
}

bool equivalentNoThrow(std::filesystem::path const& lhs, std::filesystem::path const& rhs) noexcept
{
    std::error_code errorCode;
    return std::filesystem::equivalent(lhs, rhs, errorCode) && !errorCode;
}

bool isDirectoryNoThrow(std::filesystem::path const& path) noexcept
{
    std::error_code errorCode;
    return std::filesystem::is_directory(path, errorCode) && !errorCode;
}

bool isRegularFileNoThrow(std::filesystem::path const& path) noexcept
{
    std::error_code errorCode;
    return std::filesystem::is_regular_file(path, errorCode) && !errorCode;
}

std::string trimAsciiWhitespace(std::string_view input)
{
    constexpr char const* kWhitespace = " \t\r\n";
    auto const start = input.find_first_not_of(kWhitespace);
    if (start == std::string_view::npos)
    {
        return {};
    }
    auto const end = input.find_last_not_of(kWhitespace);
    return std::string(input.substr(start, end - start + 1U));
}

bool isEnclosingPackageDir(std::filesystem::path const& dir) noexcept
{
    if (dir.filename() != "tensorrt_llm")
    {
        return false;
    }
    return isDirectoryNoThrow(dir / "include") || isDirectoryNoThrow(dir / "libs")
        || isRegularFileNoThrow(dir / "__init__.py");
}

bool isValidFmhaHeaderDir(std::filesystem::path const& dir) noexcept
{
    return isDirectoryNoThrow(dir) && isRegularFileNoThrow(dir / "KernelParams.h")
        && isRegularFileNoThrow(dir / "KernelParamsDecl.h");
}

// Resolves `.` and `..` components with POSIX semantics (resolving symlinks
// immediately before stepping up on `..`), while preserving any symlinks on
// trailing directory/file components (such as `D/tensorrt_llm/libs` or
// `tensorrt_llm/libs/libtensorrt_llm.so` pointing into an external build tree).
std::optional<std::filesystem::path> resolveDotDotPreservingTrailingSymlinks(std::filesystem::path const& inputPath)
{
    if (inputPath.empty() || !inputPath.is_absolute())
    {
        return std::nullopt;
    }

    std::filesystem::path resolved;
    for (auto const& part : inputPath)
    {
        if (part.empty() || part == ".")
        {
            continue;
        }
        if (part == "..")
        {
            std::error_code canonicalError;
            auto const physical = std::filesystem::canonical(resolved, canonicalError);
            if (canonicalError || physical.empty())
            {
                return std::nullopt;
            }
            resolved = physical.parent_path();
        }
        else
        {
            resolved /= part;
        }
    }

    if (resolved.empty())
    {
        return std::nullopt;
    }
    return resolved;
}

std::optional<std::filesystem::path> getLoadedModulePathFromAddress(void const* symbolAddress)
{
    if (symbolAddress == nullptr)
    {
        return std::nullopt;
    }

#if defined(_WIN32)
    HMODULE moduleHandle = nullptr;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            static_cast<LPCSTR>(symbolAddress), &moduleHandle)
            == 0
        || moduleHandle == nullptr)
    {
        return std::nullopt;
    }

    constexpr std::size_t kInitialBufferSize = 260U;
    constexpr std::size_t kMaxBufferSize = 32768U;
    std::vector<wchar_t> buffer(kInitialBufferSize);
    while (true)
    {
        DWORD const copiedLen = GetModuleFileNameW(moduleHandle, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (copiedLen == 0)
        {
            return std::nullopt;
        }
        if (copiedLen < buffer.size())
        {
            return std::filesystem::path(std::wstring(buffer.data(), copiedLen));
        }
        if (buffer.size() >= kMaxBufferSize)
        {
            return std::nullopt;
        }
        buffer.resize(buffer.size() * 2U);
    }
#elif defined(__linux__)
    auto const getCurrentDirectorySafe = []() -> std::optional<std::filesystem::path>
    {
        std::unique_ptr<char, decltype(&std::free)> cwd(getcwd(nullptr, 0), &std::free);
        if (!cwd || cwd.get()[0] == '\0')
        {
            return std::nullopt;
        }
        return std::filesystem::path(cwd.get());
    };

    auto const readProcSelfExe = []() -> std::optional<std::filesystem::path>
    {
        constexpr std::size_t kInitialSize = 1024U;
        constexpr std::size_t kMaxSize = 1U << 20;
        std::vector<char> buffer(kInitialSize);
        while (true)
        {
            ssize_t const copiedLen = readlink("/proc/self/exe", buffer.data(), buffer.size());
            if (copiedLen < 0)
            {
                return std::nullopt;
            }
            auto const copied = static_cast<std::size_t>(copiedLen);
            if (copied < buffer.size())
            {
                return std::filesystem::path(std::string(buffer.data(), copied));
            }
            if (buffer.size() >= kMaxSize)
            {
                return std::nullopt;
            }
            buffer.resize(buffer.size() * 2U);
        }
    };

    Dl_info info{};
    struct link_map* linkMap = nullptr;
    if (dladdr1(symbolAddress, &info, reinterpret_cast<void**>(&linkMap), RTLD_DL_LINKMAP) == 0)
    {
        return std::nullopt;
    }

    // For a loaded DSO (non-empty l_name), anchor relative loader paths against
    // the working directory captured at library load time using size-safe
    // dynamic allocation (no fixed PATH_MAX buffer).
    if (linkMap != nullptr && linkMap->l_name != nullptr && linkMap->l_name[0] != '\0')
    {
        std::filesystem::path const loaderPath(linkMap->l_name);
        if (loaderPath.is_absolute())
        {
            return loaderPath;
        }
        auto const cwd = getCurrentDirectorySafe();
        if (cwd.has_value())
        {
            return *cwd / loaderPath;
        }
        return std::nullopt;
    }

    // Main executable: l_name is empty in glibc, and info.dli_fname reflects
    // argv[0] rather than verified binary identity. Always resolve via the
    // kernel-backed /proc/self/exe symlink.
    return readProcSelfExe();
#else
    Dl_info info{};
    if (dladdr(symbolAddress, &info) == 0 || info.dli_fname == nullptr || info.dli_fname[0] == '\0')
    {
        return std::nullopt;
    }
    std::filesystem::path const loaderPath(info.dli_fname);
    if (loaderPath.is_absolute())
    {
        return loaderPath;
    }
    std::error_code cwdError;
    auto const cwd = std::filesystem::current_path(cwdError);
    if (!cwdError && !cwd.empty())
    {
        return cwd / loaderPath;
    }
    return std::nullopt;
#endif
}

std::optional<std::filesystem::path> const& getCapturedLoadedLibraryPath()
{
    static std::optional<std::filesystem::path> const sCapturedPath
        = getLoadedModulePathFromAddress(reinterpret_cast<void const*>(&packageLocationModuleAnchor));
    return sCapturedPath;
}

// Capture the loaded module path synchronously during DSO initialization (before
// dlopen returns or main starts) so relative loader paths remain anchored to the
// load-time directory even if the process later calls chdir() into another checkout.
[[maybe_unused]] bool const kLoadedModulePathCaptured = (static_cast<void>(getCapturedLoadedLibraryPath()), true);

std::vector<std::filesystem::path> collectCandidateModulePaths(std::filesystem::path const& modulePath)
{
    std::vector<std::filesystem::path> candidates;
    if (modulePath.empty() || !modulePath.is_absolute() || !existsNoThrow(modulePath))
    {
        return candidates;
    }

    std::error_code canonicalFileError;
    auto const canonicalFile = std::filesystem::canonical(modulePath, canonicalFileError);
    if (canonicalFileError || canonicalFile.empty())
    {
        return candidates;
    }

    auto const logicalPath = resolveDotDotPreservingTrailingSymlinks(modulePath);
    if (logicalPath.has_value() && equivalentNoThrow(*logicalPath, canonicalFile))
    {
        candidates.push_back(*logicalPath);
    }

    if (candidates.empty() || candidates.front() != canonicalFile)
    {
        candidates.push_back(canonicalFile);
    }

    return candidates;
}

std::string runPipShowCommand()
{
#if defined(_WIN32)
    char const* cmd = "pip show tensorrt_llm 2>NUL";
    FILE* pipe = _popen(cmd, "r");
#else
    char const* cmd = "pip show tensorrt_llm 2>/dev/null";
    FILE* pipe = popen(cmd, "r");
#endif
    if (pipe == nullptr)
    {
        return {};
    }

    std::array<char, 256> buffer{};
    std::string output;
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr)
    {
        output += buffer.data();
    }

#if defined(_WIN32)
    _pclose(pipe);
#else
    pclose(pipe);
#endif
    return output;
}

std::string joinPaths(std::vector<std::filesystem::path> const& paths)
{
    std::ostringstream stream;
    for (std::size_t idx = 0; idx < paths.size(); ++idx)
    {
        if (idx > 0)
        {
            stream << ", ";
        }
        stream << "'" << paths[idx].string() << "'";
    }
    return stream.str();
}

} // namespace

std::optional<std::filesystem::path> getLoadedLibraryPath()
{
    return getCapturedLoadedLibraryPath();
}

PackageLocationResult findPackageLocationFromModulePath(std::filesystem::path const& modulePath)
{
    PackageLocationResult result;
    if (modulePath.empty())
    {
        result.detail = "loaded library path is empty";
        return result;
    }
    if (!modulePath.is_absolute())
    {
        result.detail = "loaded library path '" + modulePath.string() + "' is relative and ambiguous";
        return result;
    }

    auto const candidates = collectCandidateModulePaths(modulePath);
    if (candidates.empty())
    {
        result.detail = "loaded library path '" + modulePath.string() + "' does not exist";
        return result;
    }

    for (auto const& candidate : candidates)
    {
        auto const moduleDir = candidate.parent_path();
        for (auto dir = moduleDir; !dir.empty();)
        {
            if (isEnclosingPackageDir(dir) && (moduleDir == dir / "libs" || moduleDir == dir))
            {
                result.packageDir = dir;
                result.parentDir = dir.parent_path();
                result.isEditable = !result.parentDir.empty() && isDirectoryNoThrow(result.parentDir / "cpp");
                result.detail = "resolved from loaded library '" + candidate.string() + "'";
                return result;
            }
            auto parent = dir.parent_path();
            if (parent == dir)
            {
                break;
            }
            dir = std::move(parent);
        }
    }

    for (auto const& candidate : candidates)
    {
        std::filesystem::path childDir;
        std::filesystem::path grandChildDir;
        for (auto dir = candidate.parent_path(); !dir.empty();)
        {
            if (childDir.filename() == "cpp" && !grandChildDir.empty()
                && (grandChildDir.filename() == "build" || isRegularFileNoThrow(grandChildDir / "CMakeCache.txt")))
            {
                auto const siblingPkg = dir / "tensorrt_llm";
                if (isDirectoryNoThrow(siblingPkg / "include"))
                {
                    result.packageDir = siblingPkg;
                    result.parentDir = dir;
                    result.isEditable = true;
                    result.detail = "resolved from build directory library '" + candidate.string() + "'";
                    return result;
                }
            }
            auto parent = dir.parent_path();
            if (parent == dir)
            {
                break;
            }
            grandChildDir = std::move(childDir);
            childDir = dir;
            dir = std::move(parent);
        }
    }

    result.detail
        = "loaded library '" + candidates.front().string() + "' is not inside a tensorrt_llm package directory";
    return result;
}

PackageLocationResult parsePipShowOutput(std::string const& output)
{
    PackageLocationResult result;
    constexpr std::string_view kLocationPrefix = "Location:";
    constexpr std::string_view kEditablePrefix = "Editable project location:";

    std::string locationValue;
    std::string editableValue;

    std::istringstream stream(output);
    std::string line;
    while (std::getline(stream, line))
    {
        std::string_view const view(line);
        if (view.size() >= kEditablePrefix.size() && view.substr(0, kEditablePrefix.size()) == kEditablePrefix)
        {
            auto value = trimAsciiWhitespace(view.substr(kEditablePrefix.size()));
            if (!value.empty())
            {
                editableValue = std::move(value);
            }
        }
        else if (view.size() >= kLocationPrefix.size() && view.substr(0, kLocationPrefix.size()) == kLocationPrefix)
        {
            auto value = trimAsciiWhitespace(view.substr(kLocationPrefix.size()));
            if (!value.empty())
            {
                locationValue = std::move(value);
            }
        }
    }

    if (!editableValue.empty())
    {
        result.parentDir = std::filesystem::path(editableValue);
        result.packageDir = result.parentDir / "tensorrt_llm";
        result.isEditable = true;
        result.detail = "resolved via 'pip show tensorrt_llm' (Editable project location)";
        return result;
    }

    if (!locationValue.empty())
    {
        result.parentDir = std::filesystem::path(locationValue);
        result.packageDir = result.parentDir / "tensorrt_llm";
        result.isEditable = false;
        result.detail = "resolved via 'pip show tensorrt_llm' (Location)";
        return result;
    }

    result.detail = "'pip show tensorrt_llm' did not return a package location";
    return result;
}

PackageLocationResult resolveTensorrtLlmPackageLocation()
{
    std::string libraryFailureDetail;
    auto const loadedPath = getLoadedLibraryPath();
    if (loadedPath.has_value())
    {
        auto fromLibrary = findPackageLocationFromModulePath(*loadedPath);
        if (fromLibrary.found())
        {
            return fromLibrary;
        }
        libraryFailureDetail = std::move(fromLibrary.detail);
    }
    else
    {
        libraryFailureDetail = "failed to determine loaded TensorRT-LLM library path";
    }

    auto fromPip = parsePipShowOutput(runPipShowCommand());
    if (fromPip.found())
    {
        return fromPip;
    }

    PackageLocationResult failure;
    failure.detail = libraryFailureDetail + "; fallback " + fromPip.detail;
    return failure;
}

JitIncludeDirsResult resolveDeepGemmIncludeDirs(PackageLocationResult const& packageLocation, bool useNvcc)
{
    JitIncludeDirsResult result;
    if (!packageLocation.found())
    {
        result.errorDetail
            = "Failed to locate TensorRT-LLM package directory for DeepGEMM JIT headers: " + packageLocation.detail;
        return result;
    }

    auto const includeDir = packageLocation.packageDir / "include";
    auto const deepGemmDir = includeDir / "deep_gemm";
    if (!isDirectoryNoThrow(deepGemmDir))
    {
        result.errorDetail = "Missing DeepGEMM JIT include directory '" + deepGemmDir.string()
            + "' (resolved TensorRT-LLM package directory: '" + packageLocation.packageDir.string() + "')";
        return result;
    }

    result.includeDirs.push_back(includeDir);
    if (!useNvcc)
    {
        auto const cudaIncludeDir = includeDir / "cuda" / "include";
        if (isDirectoryNoThrow(cudaIncludeDir))
        {
            result.includeDirs.push_back(cudaIncludeDir);
        }
    }
    return result;
}

FmhaExecPathResult resolveFmhaExecPath(
    PackageLocationResult const& packageLocation, std::string_view buildRelPath, std::string_view buildAbsDir)
{
    FmhaExecPathResult result;
    std::vector<std::filesystem::path> checkedPaths;
    auto addCandidate = [&checkedPaths](std::filesystem::path const& candidate)
    {
        if (candidate.empty())
        {
            return;
        }
        auto const normalized = candidate.lexically_normal();
        for (auto const& existing : checkedPaths)
        {
            if (existing.lexically_normal() == normalized)
            {
                return;
            }
        }
        checkedPaths.push_back(candidate);
    };

    if (packageLocation.found())
    {
        if (packageLocation.isEditable && !packageLocation.parentDir.empty() && !buildRelPath.empty())
        {
            addCandidate(packageLocation.parentDir / buildRelPath);
        }
        addCandidate(packageLocation.packageDir / "include" / "trtllm_gen_kernels" / "fmha");
    }

    if ((!packageLocation.found() || packageLocation.isEditable) && !buildAbsDir.empty())
    {
        addCandidate(std::filesystem::path(buildAbsDir));
    }

    for (auto const& candidate : checkedPaths)
    {
        if (isValidFmhaHeaderDir(candidate))
        {
            // FmhaInterface expects a file-like execPath whose parent_path() is the header directory.
            result.execPath = (candidate / "numb").string();
            return result;
        }
    }

    if (!packageLocation.found() && checkedPaths.empty())
    {
        result.errorDetail = "FMHA NVRTC kernel headers not found: failed to locate TensorRT-LLM package directory ("
            + packageLocation.detail + "). Please check the TensorRT-LLM installation.";
    }
    else
    {
        result.errorDetail
            = "FMHA NVRTC kernel headers (KernelParams.h, KernelParamsDecl.h) not found in any candidate path ["
            + joinPaths(checkedPaths) + "]";
        if (!packageLocation.found())
        {
            result.errorDetail += " (package lookup failed: " + packageLocation.detail + ")";
        }
        result.errorDetail += ". Please check the TensorRT-LLM installation.";
    }
    return result;
}

std::string const& getFmhaExecPath(std::string_view buildRelPath, std::string_view buildAbsDir)
{
    static std::string const sExecPathStr = [&]() -> std::string
    {
        auto const resolved = resolveFmhaExecPath(resolveTensorrtLlmPackageLocation(), buildRelPath, buildAbsDir);
        TLLM_CHECK_WITH_INFO(resolved.found(), "%s", resolved.errorDetail.c_str());
        return resolved.execPath;
    }();
    return sExecPathStr;
}

} // namespace common

TRTLLM_NAMESPACE_END
