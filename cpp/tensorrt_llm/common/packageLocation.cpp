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
#include <cstring>
#include <memory>
#include <sstream>
#include <string_view>
#include <system_error>

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <climits>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <deque>
#include <limits.h>
#include <link.h>
#include <sys/stat.h>
#include <utility>
#endif
#endif

TRTLLM_NAMESPACE_BEGIN

namespace common
{

namespace
{

void packageLocationModuleAnchor() noexcept {}

#if defined(__linux__)
// Headroom reserved for nested relative header paths under each JIT root so
// ordinary < PATH_MAX paths stay ordinary pathnames whenever all headers fit.
constexpr std::size_t kDeepGemmHeaderHeadroom = 128U;
constexpr std::size_t kFmhaHeaderHeadroom = 160U;

class ScopedDirFd
{
public:
    ScopedDirFd() = default;

    explicit ScopedDirFd(int fd) noexcept
        : mFd(fd)
    {
    }

    ~ScopedDirFd()
    {
        reset();
    }

    ScopedDirFd(ScopedDirFd const&) = delete;
    ScopedDirFd& operator=(ScopedDirFd const&) = delete;

    ScopedDirFd(ScopedDirFd&& other) noexcept
        : mFd(other.release())
    {
    }

    ScopedDirFd& operator=(ScopedDirFd&& other) noexcept
    {
        if (this != &other)
        {
            reset(other.release());
        }
        return *this;
    }

    [[nodiscard]] int get() const noexcept
    {
        return mFd;
    }

    [[nodiscard]] bool valid() const noexcept
    {
        return mFd >= 0;
    }

    int release() noexcept
    {
        int const fd = mFd;
        mFd = -1;
        return fd;
    }

    void reset(int newFd = -1) noexcept
    {
        if (mFd >= 0)
        {
            ::close(mFd);
        }
        mFd = newFd;
    }

private:
    int mFd{-1};
};

struct OwnedDirDescriptors
{
    std::vector<ScopedDirFd> fds;
};

std::filesystem::path procSelfFdPath(int dirFd)
{
    return std::filesystem::path("/proc/self/fd/" + std::to_string(dirFd));
}

// Keep directory descriptors out of standard-stream slots (0, 1, 2) so child
// stdio redirection cannot overwrite a /proc/self/fd/<fd> reference.
ScopedDirFd moveFdAboveStdio(ScopedDirFd&& fd) noexcept
{
    if (!fd.valid() || fd.get() > STDERR_FILENO)
    {
        return std::move(fd);
    }
    int const moved = ::fcntl(fd.get(), F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
    if (moved < 0)
    {
        return {};
    }
    return ScopedDirFd(moved);
}

bool exceedsPathMax(std::filesystem::path const& path) noexcept
{
    return path.native().size() >= static_cast<std::size_t>(PATH_MAX);
}

struct ResolvedOPath
{
    std::filesystem::path canonicalPath;
    ScopedDirFd dirFd;
    ScopedDirFd parentDirFd;
    bool isDirectory{false};
    bool isRegularFile{false};
    dev_t dev{0};
    ino_t ino{0};
};

std::optional<std::string> readLinkAtDynamic(int dirFd, char const* name)
{
    constexpr std::size_t kInitialSize = 1024U;
    constexpr std::size_t kMaxSize = 1U << 20;
    std::vector<char> buffer(kInitialSize);
    while (true)
    {
        ssize_t const copiedLen = ::readlinkat(dirFd, name, buffer.data(), buffer.size());
        if (copiedLen < 0)
        {
            return std::nullopt;
        }
        auto const copied = static_cast<std::size_t>(copiedLen);
        if (copied < buffer.size())
        {
            return std::string(buffer.data(), copied);
        }
        if (buffer.size() >= kMaxSize)
        {
            return std::nullopt;
        }
        buffer.resize(buffer.size() * 2U);
    }
}

struct PathStep
{
    std::string name;
    bool mustBeDir{false};
};

std::vector<PathStep> splitPathSteps(std::string_view rawPath, bool trailingMustBeDir)
{
    std::vector<PathStep> steps;
    std::size_t pos = 0U;
    while (pos < rawPath.size())
    {
        while (pos < rawPath.size() && rawPath[pos] == '/')
        {
            ++pos;
        }
        if (pos >= rawPath.size())
        {
            break;
        }
        std::size_t end = rawPath.find('/', pos);
        if (end == std::string_view::npos)
        {
            end = rawPath.size();
        }
        steps.push_back(PathStep{std::string(rawPath.substr(pos, end - pos)), false});
        pos = end;
    }
    if (!steps.empty() && (trailingMustBeDir || (!rawPath.empty() && rawPath.back() == '/')))
    {
        steps.back().mustBeDir = true;
    }
    return steps;
}

std::filesystem::path buildAbsolutePathFromParts(std::vector<std::string> const& parts)
{
    if (parts.empty())
    {
        return std::filesystem::path("/");
    }
    std::string out;
    for (auto const& part : parts)
    {
        out.push_back('/');
        out += part;
    }
    return std::filesystem::path(std::move(out));
}

// Component-wise Linux canonicalization using O_PATH | O_DIRECTORY | O_CLOEXEC.
// Works on >= PATH_MAX paths and beneath mode-0111 search-only ancestors, while
// preserving trailing-slash ENOTDIR semantics on both paths and symlink targets.
std::optional<ResolvedOPath> canonicalizeWithOPathFromFd(
    int startDirFd, std::filesystem::path const& inputPath, bool trackAbsoluteParts)
{
    if (inputPath.empty())
    {
        return std::nullopt;
    }

    bool const isAbs = inputPath.is_absolute();
    if (!isAbs && startDirFd < 0)
    {
        return std::nullopt;
    }

    ScopedDirFd curFd(isAbs ? ::openat(AT_FDCWD, "/", O_PATH | O_DIRECTORY | O_CLOEXEC)
                            : ::openat(startDirFd, ".", O_PATH | O_DIRECTORY | O_CLOEXEC));
    if (!curFd.valid())
    {
        return std::nullopt;
    }

    bool hasCanonicalParts = isAbs && trackAbsoluteParts;
    std::vector<std::string> curParts;
    std::deque<PathStep> queue;
    for (auto& step : splitPathSteps(inputPath.native(), false))
    {
        queue.push_back(std::move(step));
    }

    constexpr int kMaxSymlinks = 40;
    int symlinkCount = 0;

    while (!queue.empty())
    {
        PathStep step = std::move(queue.front());
        queue.pop_front();
        bool const hasMore = !queue.empty();
        bool const requireDir = hasMore || step.mustBeDir;

        if (step.name == ".")
        {
            continue;
        }
        if (step.name == "..")
        {
            ScopedDirFd parentFd(::openat(curFd.get(), "..", O_PATH | O_DIRECTORY | O_CLOEXEC));
            if (!parentFd.valid())
            {
                return std::nullopt;
            }
            curFd = std::move(parentFd);
            if (hasCanonicalParts && !curParts.empty())
            {
                curParts.pop_back();
            }
            continue;
        }

        struct stat st
        {
        };

        if (::fstatat(curFd.get(), step.name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0)
        {
            return std::nullopt;
        }

        if (S_ISLNK(st.st_mode))
        {
            if (++symlinkCount > kMaxSymlinks)
            {
                return std::nullopt;
            }
            auto const target = readLinkAtDynamic(curFd.get(), step.name.c_str());
            if (!target.has_value() || target->empty())
            {
                return std::nullopt;
            }
            if (target->front() == '/')
            {
                ScopedDirFd rootFd(::openat(AT_FDCWD, "/", O_PATH | O_DIRECTORY | O_CLOEXEC));
                if (!rootFd.valid())
                {
                    return std::nullopt;
                }
                curFd = std::move(rootFd);
                curParts.clear();
                hasCanonicalParts = trackAbsoluteParts;
            }
            auto targetSteps = splitPathSteps(*target, step.mustBeDir);
            for (auto it = targetSteps.rbegin(); it != targetSteps.rend(); ++it)
            {
                queue.push_front(std::move(*it));
            }
            continue;
        }

        if (S_ISDIR(st.st_mode))
        {
            ScopedDirFd nextFd(::openat(curFd.get(), step.name.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC));
            if (!nextFd.valid())
            {
                return std::nullopt;
            }
            curFd = std::move(nextFd);
            if (hasCanonicalParts)
            {
                curParts.push_back(std::move(step.name));
            }
            continue;
        }

        if (requireDir)
        {
            return std::nullopt;
        }

        ResolvedOPath resolved;
        if (hasCanonicalParts)
        {
            resolved.canonicalPath = buildAbsolutePathFromParts(curParts) / step.name;
        }
        resolved.parentDirFd = std::move(curFd);
        resolved.isDirectory = false;
        resolved.isRegularFile = S_ISREG(st.st_mode);
        resolved.dev = st.st_dev;
        resolved.ino = st.st_ino;
        return resolved;
    }

    struct stat dirSt
    {
    };

    if (::fstat(curFd.get(), &dirSt) != 0)
    {
        return std::nullopt;
    }
    ResolvedOPath resolved;
    if (hasCanonicalParts)
    {
        resolved.canonicalPath = buildAbsolutePathFromParts(curParts);
    }
    resolved.dirFd = std::move(curFd);
    resolved.isDirectory = S_ISDIR(dirSt.st_mode);
    resolved.isRegularFile = false;
    resolved.dev = dirSt.st_dev;
    resolved.ino = dirSt.st_ino;
    return resolved;
}

std::optional<ResolvedOPath> canonicalizeWithOPath(std::filesystem::path const& absPath)
{
    if (!absPath.is_absolute())
    {
        return std::nullopt;
    }
    return canonicalizeWithOPathFromFd(-1, absPath, /*trackAbsoluteParts=*/true);
}

ScopedDirFd openDirOPath(std::filesystem::path const& dir)
{
    if (dir.empty() || !dir.is_absolute())
    {
        return {};
    }
    if (!exceedsPathMax(dir))
    {
        ScopedDirFd fd(::openat(AT_FDCWD, dir.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC));
        if (fd.valid())
        {
            return moveFdAboveStdio(std::move(fd));
        }
        if (errno != ENAMETOOLONG)
        {
            return {};
        }
    }
    auto resolved = canonicalizeWithOPath(dir);
    if (resolved.has_value() && resolved->isDirectory)
    {
        return moveFdAboveStdio(std::move(resolved->dirFd));
    }
    return {};
}

bool isDirectoryAtFd(int dirFd, char const* relName) noexcept
{
    struct stat st
    {
    };

    return ::fstatat(dirFd, relName, &st, 0) == 0 && S_ISDIR(st.st_mode);
}

bool isRegularFileAtFd(int dirFd, char const* relName) noexcept
{
    struct stat st
    {
    };

    return ::fstatat(dirFd, relName, &st, 0) == 0 && S_ISREG(st.st_mode);
}

bool childMatchesInode(int parentFd, char const* childName, dev_t expectedDev, ino_t expectedIno) noexcept
{
    struct stat st
    {
    };

    return ::fstatat(parentFd, childName, &st, 0) == 0 && S_ISDIR(st.st_mode) && st.st_dev == expectedDev
        && st.st_ino == expectedIno;
}

bool isEnclosingPackageDirAtFd(int dirFd) noexcept
{
    return isDirectoryAtFd(dirFd, "include") || isDirectoryAtFd(dirFd, "libs")
        || isRegularFileAtFd(dirFd, "__init__.py");
}
#endif

std::optional<std::filesystem::path> canonicalPathNoThrow(std::filesystem::path const& path)
{
#if defined(__linux__)
    if (exceedsPathMax(path))
    {
        auto const resolved = canonicalizeWithOPath(path);
        if (resolved.has_value() && !resolved->canonicalPath.empty())
        {
            return resolved->canonicalPath;
        }
        return std::nullopt;
    }
#endif
    std::error_code errorCode;
    auto const canonical = std::filesystem::canonical(path, errorCode);
    if (!errorCode && !canonical.empty())
    {
        return canonical;
    }
#if defined(__linux__)
    if (errorCode == std::errc::filename_too_long)
    {
        auto const resolved = canonicalizeWithOPath(path);
        if (resolved.has_value() && !resolved->canonicalPath.empty())
        {
            return resolved->canonicalPath;
        }
    }
#endif
    return std::nullopt;
}

bool existsNoThrow(std::filesystem::path const& path) noexcept
{
#if defined(__linux__)
    if (exceedsPathMax(path))
    {
        return canonicalizeWithOPath(path).has_value();
    }
#endif
    std::error_code errorCode;
    bool const found = std::filesystem::exists(path, errorCode);
    if (!errorCode)
    {
        return found;
    }
#if defined(__linux__)
    if (errorCode == std::errc::filename_too_long)
    {
        return canonicalizeWithOPath(path).has_value();
    }
#endif
    return false;
}

bool equivalentNoThrow(std::filesystem::path const& lhs, std::filesystem::path const& rhs) noexcept
{
#if defined(__linux__)
    if (exceedsPathMax(lhs) || exceedsPathMax(rhs))
    {
        auto const lhsResolved = canonicalizeWithOPath(lhs);
        auto const rhsResolved = canonicalizeWithOPath(rhs);
        return lhsResolved.has_value() && rhsResolved.has_value() && lhsResolved->dev == rhsResolved->dev
            && lhsResolved->ino == rhsResolved->ino;
    }
#endif
    std::error_code errorCode;
    bool const eq = std::filesystem::equivalent(lhs, rhs, errorCode);
    if (!errorCode)
    {
        return eq;
    }
#if defined(__linux__)
    if (errorCode == std::errc::filename_too_long)
    {
        auto const lhsResolved = canonicalizeWithOPath(lhs);
        auto const rhsResolved = canonicalizeWithOPath(rhs);
        return lhsResolved.has_value() && rhsResolved.has_value() && lhsResolved->dev == rhsResolved->dev
            && lhsResolved->ino == rhsResolved->ino;
    }
#endif
    return false;
}

bool isDirectoryNoThrow(std::filesystem::path const& path) noexcept
{
#if defined(__linux__)
    if (exceedsPathMax(path))
    {
        auto const resolved = canonicalizeWithOPath(path);
        return resolved.has_value() && resolved->isDirectory;
    }
#endif
    std::error_code errorCode;
    bool const isDir = std::filesystem::is_directory(path, errorCode);
    if (!errorCode)
    {
        return isDir;
    }
#if defined(__linux__)
    if (errorCode == std::errc::filename_too_long)
    {
        auto const resolved = canonicalizeWithOPath(path);
        return resolved.has_value() && resolved->isDirectory;
    }
#endif
    return false;
}

bool isRegularFileNoThrow(std::filesystem::path const& path) noexcept
{
#if defined(__linux__)
    if (exceedsPathMax(path))
    {
        auto const resolved = canonicalizeWithOPath(path);
        return resolved.has_value() && resolved->isRegularFile;
    }
#endif
    std::error_code errorCode;
    bool const isFile = std::filesystem::is_regular_file(path, errorCode);
    if (!errorCode)
    {
        return isFile;
    }
#if defined(__linux__)
    if (errorCode == std::errc::filename_too_long)
    {
        auto const resolved = canonicalizeWithOPath(path);
        return resolved.has_value() && resolved->isRegularFile;
    }
#endif
    return false;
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
            auto const physical = canonicalPathNoThrow(resolved);
            if (!physical.has_value() || physical->empty())
            {
                return std::nullopt;
            }
            resolved = physical->parent_path();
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

struct CapturedLoadedLibrary
{
    std::optional<std::filesystem::path> path;
#if defined(__linux__)
    // Retained only when a relative DSO load occurred in a directory where
    // getcwd() failed (e.g. >PATH_MAX with a mode-0111 search-only ancestor).
    ScopedDirFd loadCwdFd;
    std::filesystem::path relativeLoaderPath;
#endif
};

CapturedLoadedLibrary captureLoadedLibraryFromAddress(void const* symbolAddress)
{
    CapturedLoadedLibrary captured;
    if (symbolAddress == nullptr)
    {
        return captured;
    }

#if defined(_WIN32)
    HMODULE moduleHandle = nullptr;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            static_cast<LPCSTR>(symbolAddress), &moduleHandle)
            == 0
        || moduleHandle == nullptr)
    {
        return captured;
    }

    constexpr std::size_t kInitialBufferSize = 260U;
    constexpr std::size_t kMaxBufferSize = 32768U;
    std::vector<wchar_t> buffer(kInitialBufferSize);
    while (true)
    {
        DWORD const copiedLen = GetModuleFileNameW(moduleHandle, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (copiedLen == 0)
        {
            return captured;
        }
        if (copiedLen < buffer.size())
        {
            captured.path = std::filesystem::path(std::wstring(buffer.data(), copiedLen));
            return captured;
        }
        if (buffer.size() >= kMaxBufferSize)
        {
            return captured;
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
        return captured;
    }

    // For a loaded DSO (non-empty l_name), anchor relative loader paths against
    // the working directory captured at library load time using size-safe
    // dynamic allocation (no fixed PATH_MAX buffer). If getcwd() fails (for
    // example EACCES on a >PATH_MAX origin beneath a mode-0111 ancestor),
    // retain an O_PATH fd to "." so resolution still works after chdir().
    if (linkMap != nullptr && linkMap->l_name != nullptr && linkMap->l_name[0] != '\0')
    {
        std::filesystem::path const loaderPath(linkMap->l_name);
        if (loaderPath.is_absolute())
        {
            captured.path = loaderPath;
            return captured;
        }
        auto const cwd = getCurrentDirectorySafe();
        if (cwd.has_value())
        {
            captured.path = *cwd / loaderPath;
            return captured;
        }
        ScopedDirFd cwdFd = moveFdAboveStdio(ScopedDirFd(::openat(AT_FDCWD, ".", O_PATH | O_DIRECTORY | O_CLOEXEC)));
        if (cwdFd.valid())
        {
            captured.loadCwdFd = std::move(cwdFd);
            captured.relativeLoaderPath = loaderPath;
        }
        return captured;
    }

    // Main executable: l_name is empty in glibc, and info.dli_fname reflects
    // argv[0] rather than verified binary identity. Always resolve via the
    // kernel-backed /proc/self/exe symlink.
    captured.path = readProcSelfExe();
    return captured;
#else
    Dl_info info{};
    if (dladdr(symbolAddress, &info) == 0 || info.dli_fname == nullptr || info.dli_fname[0] == '\0')
    {
        return captured;
    }
    std::filesystem::path const loaderPath(info.dli_fname);
    if (loaderPath.is_absolute())
    {
        captured.path = loaderPath;
        return captured;
    }
    std::error_code cwdError;
    auto const cwd = std::filesystem::current_path(cwdError);
    if (!cwdError && !cwd.empty())
    {
        captured.path = cwd / loaderPath;
    }
    return captured;
#endif
}

CapturedLoadedLibrary const& getCapturedLoadedLibrary()
{
    static CapturedLoadedLibrary const sCaptured
        = captureLoadedLibraryFromAddress(reinterpret_cast<void const*>(&packageLocationModuleAnchor));
    return sCaptured;
}

// Capture the loaded module path (or fallback O_PATH cwd fd when getcwd fails)
// synchronously during DSO initialization before dlopen returns or main starts.
[[maybe_unused]] bool const kLoadedModulePathCaptured = (static_cast<void>(getCapturedLoadedLibrary()), true);

#if defined(__linux__)
// Resolves package location from a load-time O_PATH CWD fd and relative module
// path without calling getcwd() or readdir() (supports >PATH_MAX origins under
// mode-0111 search-only ancestors).
PackageLocationResult findPackageLocationFromRelativeFd(int baseDirFd, std::filesystem::path const& relModulePath)
{
    PackageLocationResult result;
    if (baseDirFd < 0 || relModulePath.empty() || relModulePath.is_absolute())
    {
        result.detail = "relative load-time directory anchor is invalid";
        return result;
    }

    auto canonicalMod = canonicalizeWithOPathFromFd(baseDirFd, relModulePath, /*trackAbsoluteParts=*/false);
    if (!canonicalMod.has_value() || !canonicalMod->parentDirFd.valid())
    {
        result.detail = "loaded relative library '" + relModulePath.string() + "' does not exist";
        return result;
    }

    auto makeFdPackageResult = [](ScopedDirFd&& pkgFd, ScopedDirFd&& parentFd, bool isEditable, std::string detail)
    {
        PackageLocationResult out;
        pkgFd = moveFdAboveStdio(std::move(pkgFd));
        if (!pkgFd.valid())
        {
            out.detail = "failed to relocate package directory descriptor above standard streams";
            return out;
        }
        auto handle = std::shared_ptr<OwnedDirDescriptors>(new OwnedDirDescriptors());
        int const pkgRaw = pkgFd.get();
        handle->fds.push_back(std::move(pkgFd));
        out.packageDir = procSelfFdPath(pkgRaw);
        out.accessPackageDir = out.packageDir;
        if (parentFd.valid())
        {
            parentFd = moveFdAboveStdio(std::move(parentFd));
            if (parentFd.valid())
            {
                int const parentRaw = parentFd.get();
                handle->fds.push_back(std::move(parentFd));
                out.parentDir = procSelfFdPath(parentRaw);
                out.accessParentDir = out.parentDir;
            }
        }
        out.isEditable = isEditable;
        out.detail = std::move(detail);
        out.dirHandle = std::move(handle);
        return out;
    };

    // Pass helpers using O_PATH + fstatat inode matching (no readdir or getcwd).
    auto findEnclosingPackageWalkingUp = [&](int startModuleDirFd) -> std::optional<PackageLocationResult>
    {
        ScopedDirFd curFd(::openat(startModuleDirFd, ".", O_PATH | O_DIRECTORY | O_CLOEXEC));
        struct stat curSt
        {
        };
        if (!curFd.valid() || ::fstat(curFd.get(), &curSt) != 0)
        {
            return std::nullopt;
        }

        ScopedDirFd childFd;
        struct stat childSt
        {
        };
        bool hasChild = false;

        for (int depth = 0; depth <= 1; ++depth)
        {
            ScopedDirFd parentFd(::openat(curFd.get(), "..", O_PATH | O_DIRECTORY | O_CLOEXEC));
            struct stat parentSt
            {
            };
            bool const hasParent = parentFd.valid() && ::fstat(parentFd.get(), &parentSt) == 0
                && !(parentSt.st_dev == curSt.st_dev && parentSt.st_ino == curSt.st_ino);

            if (hasParent && childMatchesInode(parentFd.get(), "tensorrt_llm", curSt.st_dev, curSt.st_ino)
                && isEnclosingPackageDirAtFd(curFd.get()))
            {
                bool const moduleInPkg = (depth == 0)
                    || (depth == 1 && hasChild
                        && childMatchesInode(curFd.get(), "libs", childSt.st_dev, childSt.st_ino));
                if (moduleInPkg)
                {
                    bool const isEditable = isDirectoryAtFd(parentFd.get(), "cpp");
                    return makeFdPackageResult(std::move(curFd), std::move(parentFd), isEditable,
                        "resolved from loaded relative library '" + relModulePath.string() + "'");
                }
            }

            if (!hasParent)
            {
                break;
            }
            childFd = std::move(curFd);
            childSt = curSt;
            hasChild = true;
            curFd = std::move(parentFd);
            curSt = parentSt;
        }
        return std::nullopt;
    };

    auto findBuildTreeWalkingUp = [&](int startModuleDirFd) -> std::optional<PackageLocationResult>
    {
        ScopedDirFd curFd(::openat(startModuleDirFd, ".", O_PATH | O_DIRECTORY | O_CLOEXEC));
        struct stat curSt
        {
        };
        if (!curFd.valid() || ::fstat(curFd.get(), &curSt) != 0)
        {
            return std::nullopt;
        }

        ScopedDirFd childFd;
        struct stat childSt
        {
        };
        bool hasChild = false;
        ScopedDirFd grandChildFd;
        struct stat grandChildSt
        {
        };
        bool hasGrandChild = false;

        while (true)
        {
            if (hasChild && hasGrandChild && childMatchesInode(curFd.get(), "cpp", childSt.st_dev, childSt.st_ino)
                && (childMatchesInode(childFd.get(), "build", grandChildSt.st_dev, grandChildSt.st_ino)
                    || isRegularFileAtFd(grandChildFd.get(), "CMakeCache.txt")))
            {
                ScopedDirFd siblingPkg(::openat(curFd.get(), "tensorrt_llm", O_PATH | O_DIRECTORY | O_CLOEXEC));
                if (siblingPkg.valid() && isDirectoryAtFd(siblingPkg.get(), "include"))
                {
                    return makeFdPackageResult(std::move(siblingPkg), std::move(curFd), /*isEditable=*/true,
                        "resolved from build directory library '" + relModulePath.string() + "'");
                }
            }

            ScopedDirFd parentFd(::openat(curFd.get(), "..", O_PATH | O_DIRECTORY | O_CLOEXEC));
            struct stat parentSt
            {
            };
            bool const hasParent = parentFd.valid() && ::fstat(parentFd.get(), &parentSt) == 0
                && !(parentSt.st_dev == curSt.st_dev && parentSt.st_ino == curSt.st_ino);
            if (!hasParent)
            {
                break;
            }
            grandChildFd = std::move(childFd);
            grandChildSt = childSt;
            hasGrandChild = hasChild;
            childFd = std::move(curFd);
            childSt = curSt;
            hasChild = true;
            curFd = std::move(parentFd);
            curSt = parentSt;
        }
        return std::nullopt;
    };

    // Prepare the logical loading directory anchor (resolving any `..` physically
    // while preserving trailing directory symlinks such as `libs`).
    ScopedDirFd anchorFd(::openat(baseDirFd, ".", O_PATH | O_DIRECTORY | O_CLOEXEC));
    std::vector<std::string> tailParts;
    bool logicalOk = anchorFd.valid();
    for (auto const& part : relModulePath.parent_path())
    {
        if (!logicalOk)
        {
            break;
        }
        auto const name = part.string();
        if (name.empty() || name == ".")
        {
            continue;
        }
        if (name == "..")
        {
            for (auto const& pending : tailParts)
            {
                ScopedDirFd nextFd(::openat(anchorFd.get(), pending.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC));
                if (!nextFd.valid())
                {
                    logicalOk = false;
                    break;
                }
                anchorFd = std::move(nextFd);
            }
            tailParts.clear();
            if (!logicalOk)
            {
                break;
            }
            ScopedDirFd upFd(::openat(anchorFd.get(), "..", O_PATH | O_DIRECTORY | O_CLOEXEC));
            if (!upFd.valid())
            {
                logicalOk = false;
                break;
            }
            anchorFd = std::move(upFd);
        }
        else
        {
            tailParts.push_back(name);
        }
    }

    // Pass 1 (enclosing tensorrt_llm package): check logical path BEFORE canonical path,
    // and check BOTH before falling back to cpp/build inference (matching ordinary lookup).
    if (logicalOk && !tailParts.empty())
    {
        // 1a: `libs/<so>` loaded directly from inside `tensorrt_llm` when `libs` may be a symlink.
        if (tailParts.size() == 1U && tailParts.back() == "libs")
        {
            struct stat anchorSt
            {
            };

            ScopedDirFd parentFd(::openat(anchorFd.get(), "..", O_PATH | O_DIRECTORY | O_CLOEXEC));

            struct stat parentSt
            {
            };

            if (parentFd.valid() && ::fstat(anchorFd.get(), &anchorSt) == 0 && ::fstat(parentFd.get(), &parentSt) == 0
                && !(parentSt.st_dev == anchorSt.st_dev && parentSt.st_ino == anchorSt.st_ino)
                && childMatchesInode(parentFd.get(), "tensorrt_llm", anchorSt.st_dev, anchorSt.st_ino)
                && isEnclosingPackageDirAtFd(anchorFd.get()))
            {
                bool const isEditable = isDirectoryAtFd(parentFd.get(), "cpp");
                return makeFdPackageResult(std::move(anchorFd), std::move(parentFd), isEditable,
                    "resolved from loaded relative library '" + relModulePath.string() + "'");
            }
        }

        // 1b: `.../tensorrt_llm/<so>` or `.../tensorrt_llm/libs/<so>` preserving trailing directory symlinks.
        std::size_t pkgIdx = std::string::npos;
        if (tailParts.back() == "tensorrt_llm")
        {
            pkgIdx = tailParts.size() - 1U;
        }
        else if (tailParts.size() >= 2U && tailParts.back() == "libs"
            && tailParts[tailParts.size() - 2U] == "tensorrt_llm")
        {
            pkgIdx = tailParts.size() - 2U;
        }

        if (pkgIdx != std::string::npos)
        {
            ScopedDirFd walkFd(::openat(anchorFd.get(), ".", O_PATH | O_DIRECTORY | O_CLOEXEC));
            ScopedDirFd parentFd;
            for (std::size_t idx = 0U; idx <= pkgIdx && walkFd.valid(); ++idx)
            {
                if (idx == pkgIdx)
                {
                    parentFd = ScopedDirFd(::openat(walkFd.get(), ".", O_PATH | O_DIRECTORY | O_CLOEXEC));
                }
                ScopedDirFd nextFd(::openat(walkFd.get(), tailParts[idx].c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC));
                walkFd = std::move(nextFd);
            }
            if (walkFd.valid() && isEnclosingPackageDirAtFd(walkFd.get()))
            {
                bool const isEditable = parentFd.valid() && isDirectoryAtFd(parentFd.get(), "cpp");
                return makeFdPackageResult(std::move(walkFd), std::move(parentFd), isEditable,
                    "resolved from loaded relative library '" + relModulePath.string() + "'");
            }
        }
    }

    ScopedDirFd logicalModuleDirFd;
    if (logicalOk)
    {
        logicalModuleDirFd = ScopedDirFd(::openat(anchorFd.get(), ".", O_PATH | O_DIRECTORY | O_CLOEXEC));
        for (auto const& pending : tailParts)
        {
            if (!logicalModuleDirFd.valid())
            {
                break;
            }
            logicalModuleDirFd
                = ScopedDirFd(::openat(logicalModuleDirFd.get(), pending.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC));
        }
    }

    // 1c: Enclosing tensorrt_llm package from logical loading directory (e.g. `./libprobe.so` from `libs`).
    if (logicalModuleDirFd.valid())
    {
        if (auto fromLogicalPkg = findEnclosingPackageWalkingUp(logicalModuleDirFd.get());
            fromLogicalPkg.has_value() && fromLogicalPkg->found())
        {
            return std::move(*fromLogicalPkg);
        }
    }

    // 1d: Enclosing tensorrt_llm package from canonical module directory (e.g. release-image `lib` symlink or wheel
    // target).
    if (auto fromCanonicalPkg = findEnclosingPackageWalkingUp(canonicalMod->parentDirFd.get());
        fromCanonicalPkg.has_value() && fromCanonicalPkg->found())
    {
        return std::move(*fromCanonicalPkg);
    }

    // Pass 2 (cpp/build sibling fallback): check logical directory then canonical directory.
    if (logicalModuleDirFd.valid())
    {
        if (auto fromLogicalBuild = findBuildTreeWalkingUp(logicalModuleDirFd.get());
            fromLogicalBuild.has_value() && fromLogicalBuild->found())
        {
            return std::move(*fromLogicalBuild);
        }
    }

    if (auto fromCanonicalBuild = findBuildTreeWalkingUp(canonicalMod->parentDirFd.get());
        fromCanonicalBuild.has_value() && fromCanonicalBuild->found())
    {
        return std::move(*fromCanonicalBuild);
    }

    result.detail = "loaded relative library '" + relModulePath.string() + "' is not inside a tensorrt_llm package";
    return result;
}
#endif

std::vector<std::filesystem::path> collectCandidateModulePaths(std::filesystem::path const& modulePath)
{
    std::vector<std::filesystem::path> candidates;
    if (modulePath.empty() || !modulePath.is_absolute() || !existsNoThrow(modulePath))
    {
        return candidates;
    }

    auto const canonicalFile = canonicalPathNoThrow(modulePath);
    if (!canonicalFile.has_value() || canonicalFile->empty())
    {
        return candidates;
    }

    auto const logicalPath = resolveDotDotPreservingTrailingSymlinks(modulePath);
    if (logicalPath.has_value() && equivalentNoThrow(*logicalPath, *canonicalFile))
    {
        candidates.push_back(*logicalPath);
    }

    if (candidates.empty() || candidates.front() != *canonicalFile)
    {
        candidates.push_back(*canonicalFile);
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
    return getCapturedLoadedLibrary().path;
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
    auto const& captured = getCapturedLoadedLibrary();
    if (captured.path.has_value())
    {
        auto fromLibrary = findPackageLocationFromModulePath(*captured.path);
        if (fromLibrary.found())
        {
            return fromLibrary;
        }
        libraryFailureDetail = std::move(fromLibrary.detail);
    }
#if defined(__linux__)
    else if (captured.loadCwdFd.valid())
    {
        auto fromRelativeFd = findPackageLocationFromRelativeFd(captured.loadCwdFd.get(), captured.relativeLoaderPath);
        if (fromRelativeFd.found())
        {
            return fromRelativeFd;
        }
        libraryFailureDetail = std::move(fromRelativeFd.detail);
    }
#endif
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

    auto const& effectivePkgDir = packageLocation.usablePackageDir();
    auto const includeDir = effectivePkgDir / "include";
    auto const deepGemmDir = includeDir / "deep_gemm";
    if (!isDirectoryNoThrow(deepGemmDir))
    {
        auto const logicalDeepGemmDir = packageLocation.packageDir / "include" / "deep_gemm";
        result.errorDetail = "Missing DeepGEMM JIT include directory '" + logicalDeepGemmDir.string()
            + "' (resolved TensorRT-LLM package directory: '" + packageLocation.packageDir.string() + "')";
        return result;
    }

    std::filesystem::path usableIncludeDir = includeDir;
#if defined(__linux__)
    auto const canonicalInclude = canonicalPathNoThrow(includeDir);
    bool const needsFd = !canonicalInclude.has_value()
        || canonicalInclude->native().size() + kDeepGemmHeaderHeadroom >= static_cast<std::size_t>(PATH_MAX)
        || includeDir.native().rfind("/proc/self/fd/", 0U) == 0U;
    if (needsFd)
    {
        ScopedDirFd incFd = openDirOPath(includeDir);
        if (!incFd.valid())
        {
            auto const logicalIncludeDir = packageLocation.packageDir / "include";
            result.errorDetail = "Failed to open DeepGEMM JIT include directory '" + logicalIncludeDir.string() + "'";
            return result;
        }
        int const rawFd = incFd.get();
        auto handle = std::shared_ptr<OwnedDirDescriptors>(new OwnedDirDescriptors());
        handle->fds.push_back(std::move(incFd));
        result.dirHandle = std::move(handle);
        result.inheritedDirFds.push_back(rawFd);
        usableIncludeDir = procSelfFdPath(rawFd);
    }
    else if (includeDir.native().size() + kDeepGemmHeaderHeadroom >= static_cast<std::size_t>(PATH_MAX))
    {
        // Deep alias pointing to a short physical installation: return the short canonical path.
        usableIncludeDir = *canonicalInclude;
    }
#endif

    result.includeDirs.push_back(usableIncludeDir);
    if (!useNvcc)
    {
        // Always include the packaged CUDA header candidate on the NVRTC path so
        // cached include lists remain usable if packaged CUDA headers are restored
        // after an initial lookup where only include/deep_gemm existed.
        result.includeDirs.push_back(usableIncludeDir / "cuda" / "include");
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
        auto const& effectivePkgDir = packageLocation.usablePackageDir();
        auto const& effectiveParentDir = packageLocation.usableParentDir();
        if (packageLocation.isEditable && !effectiveParentDir.empty() && !buildRelPath.empty())
        {
            addCandidate(effectiveParentDir / buildRelPath);
        }
        addCandidate(effectivePkgDir / "include" / "trtllm_gen_kernels" / "fmha");
    }

    if ((!packageLocation.found() || packageLocation.isEditable) && !buildAbsDir.empty())
    {
        addCandidate(std::filesystem::path(buildAbsDir));
    }

    for (auto const& candidate : checkedPaths)
    {
        if (isValidFmhaHeaderDir(candidate))
        {
            std::filesystem::path effectiveDir = candidate;
#if defined(__linux__)
            auto const canonicalCandidate = canonicalPathNoThrow(candidate);
            bool const needsFd = !canonicalCandidate.has_value()
                || canonicalCandidate->native().size() + kFmhaHeaderHeadroom >= static_cast<std::size_t>(PATH_MAX)
                || candidate.native().rfind("/proc/self/fd/", 0U) == 0U;
            if (needsFd)
            {
                ScopedDirFd fmhaFd = openDirOPath(candidate);
                if (!fmhaFd.valid())
                {
                    continue;
                }
                int const rawFd = fmhaFd.get();
                auto handle = std::shared_ptr<OwnedDirDescriptors>(new OwnedDirDescriptors());
                handle->fds.push_back(std::move(fmhaFd));
                result.dirHandle = std::move(handle);
                effectiveDir = procSelfFdPath(rawFd);
            }
            else if (candidate.native().size() + kFmhaHeaderHeadroom >= static_cast<std::size_t>(PATH_MAX))
            {
                // Deep alias pointing to a short physical installation: return the short canonical path.
                effectiveDir = *canonicalCandidate;
            }
#endif
            // FmhaInterface expects a file-like execPath whose parent_path() is the header directory.
            result.execPath = (effectiveDir / "numb").string();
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
    static FmhaExecPathResult const sResolved = [&]() -> FmhaExecPathResult
    {
        auto resolved = resolveFmhaExecPath(resolveTensorrtLlmPackageLocation(), buildRelPath, buildAbsDir);
        TLLM_CHECK_WITH_INFO(resolved.found(), "%s", resolved.errorDetail.c_str());
        return resolved;
    }();
    return sResolved.execPath;
}

#if !defined(_WIN32)
int runCommandWithInheritedFds(
    std::vector<std::string> const& command, std::vector<int> const& inheritedDirFds, std::string* capturedOutput)
{
    if (command.empty() || command[0].empty())
    {
        return -1;
    }

    class ScopedFd
    {
    public:
        ScopedFd() = default;

        explicit ScopedFd(int fd) noexcept
            : mFd(fd)
        {
        }

        ~ScopedFd()
        {
            reset();
        }

        ScopedFd(ScopedFd const&) = delete;
        ScopedFd& operator=(ScopedFd const&) = delete;

        ScopedFd(ScopedFd&& other) noexcept
            : mFd(other.release())
        {
        }

        ScopedFd& operator=(ScopedFd&& other) noexcept
        {
            if (this != &other)
            {
                reset(other.release());
            }
            return *this;
        }

        [[nodiscard]] int get() const noexcept
        {
            return mFd;
        }

        [[nodiscard]] int release() noexcept
        {
            int const fd = mFd;
            mFd = -1;
            return fd;
        }

        void reset(int nextFd = -1) noexcept
        {
            if (mFd >= 0)
            {
                ::close(mFd);
            }
            mFd = nextFd;
        }

    private:
        int mFd{-1};
    };

    // Declared before pipe fds so if capturedOutput->append() throws, the read ends of
    // both pipes close first (preventing child write deadlock) before waitpid() reaps pid.
    class ScopedChildProcess
    {
    public:
        ScopedChildProcess() = default;

        ~ScopedChildProcess()
        {
            if (mPid > 0)
            {
                int ignoredStatus = 0;
                (void) wait(ignoredStatus);
            }
        }

        ScopedChildProcess(ScopedChildProcess const&) = delete;
        ScopedChildProcess& operator=(ScopedChildProcess const&) = delete;

        void adopt(pid_t pid) noexcept
        {
            mPid = pid;
        }

        bool wait(int& status) noexcept
        {
            if (mPid <= 0)
            {
                return false;
            }
            pid_t const target = mPid;
            while (::waitpid(target, &status, 0) < 0)
            {
                if (errno != EINTR)
                {
                    mPid = -1;
                    return false;
                }
            }
            mPid = -1;
            return true;
        }

    private:
        pid_t mPid{-1};
    };

    // Precompute ordered candidate pathnames in the parent without pre-filtering via
    // access() so the child's ordered execve() attempts apply glibc execvp() selection
    // and error precedence. Skip raw PATH directory entries with length >= PATH_MAX and
    // preserve the raw directory spelling when appending '/' + command[0] so eligible
    // entries near PATH_MAX reach execve() and report ENAMETOOLONG natively.
    std::vector<std::string> candidates;
    bool const searchedPath = (command[0].find('/') == std::string::npos);
    if (!searchedPath)
    {
        candidates.push_back(command[0]);
    }
    else
    {
#ifdef PATH_MAX
        constexpr std::size_t kMaxPathDirBytes = static_cast<std::size_t>(PATH_MAX);
#else
        constexpr std::size_t kMaxPathDirBytes = 4096U;
#endif
        char const* pathEnv = std::getenv("PATH");
        std::string_view const pathView
            = (pathEnv != nullptr) ? std::string_view(pathEnv) : std::string_view("/bin:/usr/bin");
        std::size_t pos = 0U;
        while (pos <= pathView.size())
        {
            std::size_t next = pathView.find(':', pos);
            if (next == std::string_view::npos)
            {
                next = pathView.size();
            }
            std::string_view const dir = pathView.substr(pos, next - pos);
            if (dir.size() < kMaxPathDirBytes)
            {
                if (dir.empty())
                {
                    candidates.push_back(command[0]);
                }
                else
                {
                    std::string candidateStr;
                    candidateStr.reserve(dir.size() + 1U + command[0].size());
                    candidateStr.append(dir);
                    candidateStr.push_back('/');
                    candidateStr.append(command[0]);
                    candidates.push_back(std::move(candidateStr));
                }
            }
            if (next == pathView.size())
            {
                break;
            }
            pos = next + 1U;
        }
    }
    if (candidates.empty())
    {
        if (capturedOutput != nullptr)
        {
            *capturedOutput = "failed to execute '" + command[0] + "': " + std::strerror(ENOENT);
        }
        return 127;
    }

    // Prepare all child-read pointer tables before opening pipes so an allocation
    // failure cannot leak file descriptors and the child performs zero allocations.
    std::vector<char const*> candidatePaths;
    candidatePaths.reserve(candidates.size());
    for (auto const& candidate : candidates)
    {
        candidatePaths.push_back(candidate.c_str());
    }

    std::vector<char*> argv;
    argv.reserve(command.size() + 1U);
    for (auto const& arg : command)
    {
        argv.push_back(const_cast<char*>(arg.c_str()));
    }
    argv.push_back(nullptr);

    // Pre-sized /bin/sh fallback argv for executable scripts without a #! shebang (ENOEXEC).
    // Slot [2] is populated with the failing candidate path in the child before execve().
    static char shPath[] = "/bin/sh";
    static char shEndOpts[] = "--";
    std::vector<char*> shArgv;
    shArgv.reserve(command.size() + 3U);
    shArgv.push_back(shPath);
    shArgv.push_back(shEndOpts);
    shArgv.push_back(nullptr);
    for (std::size_t idx = 1U; idx < command.size(); ++idx)
    {
        shArgv.push_back(const_cast<char*>(command[idx].c_str()));
    }
    shArgv.push_back(nullptr);

    auto openCloexecPipeAboveStdio = [](ScopedFd& readEnd, ScopedFd& writeEnd) -> bool
    {
        int rawFds[2] = {-1, -1};
#if defined(__linux__)
        if (::pipe2(rawFds, O_CLOEXEC) != 0)
        {
            return false;
        }
#else
        if (::pipe(rawFds) != 0)
        {
            return false;
        }
        if (::fcntl(rawFds[0], F_SETFD, FD_CLOEXEC) != 0 || ::fcntl(rawFds[1], F_SETFD, FD_CLOEXEC) != 0)
        {
            int const savedErr = errno;
            ::close(rawFds[0]);
            ::close(rawFds[1]);
            errno = savedErr;
            return false;
        }
#endif
        ScopedFd localRead(rawFds[0]);
        ScopedFd localWrite(rawFds[1]);
        // Relocate pipe ends above standard-stream slots (0, 1, 2) so redirecting
        // stdout/stderr in the child cannot close or overwrite the pipes when stdio was closed.
        auto moveAboveStdio = [](ScopedFd& fd) -> bool
        {
            if (fd.get() > STDERR_FILENO)
            {
                return true;
            }
            int const moved = ::fcntl(fd.get(), F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
            if (moved < 0)
            {
                return false;
            }
            fd.reset(moved);
            return true;
        };
        if (!moveAboveStdio(localRead) || !moveAboveStdio(localWrite))
        {
            return false;
        }
        readEnd = std::move(localRead);
        writeEnd = std::move(localWrite);
        return true;
    };

    ScopedChildProcess childReaper;
    ScopedFd outRead;
    ScopedFd outWrite;
    ScopedFd errRead;
    ScopedFd errWrite;
    if (!openCloexecPipeAboveStdio(outRead, outWrite) || !openCloexecPipeAboveStdio(errRead, errWrite))
    {
        int const err = errno;
        if (capturedOutput != nullptr)
        {
            *capturedOutput = "failed to launch '" + command[0] + "': " + std::strerror(err);
        }
        return -1;
    }

    struct ExecFailure
    {
        int errnum;
        std::size_t candidateIdx;
    };

    constexpr std::size_t kLaunchStepFailureIdx = static_cast<std::size_t>(-1);

    char const* const* candidatePathsPtr = candidatePaths.data();
    std::size_t const candidateCount = candidatePaths.size();
    char* const* argvPtr = argv.data();
    char** shArgvPtr = shArgv.data();
    char* const* envPtr = ::environ;
    int const* fdsData = inheritedDirFds.data();
    std::size_t const fdsCount = inheritedDirFds.size();
    int const outReadFd = outRead.get();
    int const outWriteFd = outWrite.get();
    int const errReadFd = errRead.get();
    int const errWriteFd = errWrite.get();

    pid_t const pid = ::fork();
    if (pid < 0)
    {
        int const err = errno;
        if (capturedOutput != nullptr)
        {
            *capturedOutput = "failed to launch '" + command[0] + "': " + std::strerror(err);
        }
        return -1;
    }

    if (pid == 0)
    {
        ::close(outReadFd);
        ::close(errReadFd);

        auto reportFailureAndExit = [errWriteFd](int errnum, std::size_t candidateIdx, int exitCode) -> void
        {
            ExecFailure const failure{errnum, candidateIdx};
            char const* ptr = reinterpret_cast<char const*>(&failure);
            std::size_t remaining = sizeof(failure);
            while (remaining > 0U)
            {
                ssize_t const written = ::write(errWriteFd, ptr, remaining);
                if (written > 0)
                {
                    ptr += written;
                    remaining -= static_cast<std::size_t>(written);
                }
                else if (written < 0 && errno == EINTR)
                {
                    continue;
                }
                else
                {
                    break;
                }
            }
            ::close(errWriteFd);
            ::_exit(exitCode);
        };

        if (::dup2(outWriteFd, STDOUT_FILENO) < 0 || ::dup2(outWriteFd, STDERR_FILENO) < 0)
        {
            reportFailureAndExit(errno, kLaunchStepFailureIdx, 127);
        }
        ::close(outWriteFd);

        for (std::size_t idx = 0U; idx < fdsCount; ++idx)
        {
            int const fd = fdsData[idx];
            if (fd > STDERR_FILENO && fd != errWriteFd)
            {
                int const flags = ::fcntl(fd, F_GETFD);
                if (flags >= 0)
                {
                    (void) ::fcntl(fd, F_SETFD, flags & ~FD_CLOEXEC);
                }
            }
        }

        int lastErr = ENOENT;
        std::size_t lastIdx = 0U;
        bool gotEacces = false;
        std::size_t eaccesIdx = 0U;
        for (std::size_t idx = 0U; idx < candidateCount; ++idx)
        {
            char const* const candidate = candidatePathsPtr[idx];
            ::execve(candidate, argvPtr, envPtr);
            int err = errno;
            if (err == ENOEXEC)
            {
                shArgvPtr[2] = const_cast<char*>(candidate);
                ::execve(shPath, shArgvPtr, envPtr);
                err = errno;
            }
            // Match glibc __execvpe_common(): continue searching PATH only for missing or
            // inaccessible entries while remembering the first EACCES; stop immediately on
            // execution errors such as ETXTBSY, ELOOP, or ENOMEM.
            if (err == EACCES)
            {
                if (!gotEacces)
                {
                    gotEacces = true;
                    eaccesIdx = idx;
                }
                continue;
            }
            if (err == ENOENT || err == ESTALE || err == ENOTDIR || err == ENODEV || err == ETIMEDOUT)
            {
                lastErr = err;
                lastIdx = idx;
                continue;
            }
            gotEacces = false;
            lastErr = err;
            lastIdx = idx;
            break;
        }
        if (gotEacces)
        {
            lastErr = EACCES;
            lastIdx = eaccesIdx;
        }
        reportFailureAndExit(lastErr, lastIdx, (lastErr == ENOENT || lastErr == ENOTDIR) ? 127 : 126);
    }

    childReaper.adopt(pid);
    outWrite.reset();
    errWrite.reset();

    std::array<char, 256> buffer{};
    while (true)
    {
        ssize_t const nRead = ::read(outReadFd, buffer.data(), buffer.size());
        if (nRead > 0)
        {
            if (capturedOutput != nullptr)
            {
                capturedOutput->append(buffer.data(), static_cast<std::size_t>(nRead));
            }
        }
        else if (nRead == 0)
        {
            break;
        }
        else if (errno != EINTR)
        {
            break;
        }
    }
    outRead.reset();

    ExecFailure execFailure{0, kLaunchStepFailureIdx};
    std::size_t errBytesRead = 0U;
    char* errPtr = reinterpret_cast<char*>(&execFailure);
    while (errBytesRead < sizeof(execFailure))
    {
        ssize_t const nRead = ::read(errReadFd, errPtr + errBytesRead, sizeof(execFailure) - errBytesRead);
        if (nRead > 0)
        {
            errBytesRead += static_cast<std::size_t>(nRead);
        }
        else if (nRead == 0)
        {
            break;
        }
        else if (errno != EINTR)
        {
            break;
        }
    }
    errRead.reset();

    int status = 0;
    if (!childReaper.wait(status))
    {
        return -1;
    }

    if (errBytesRead == sizeof(execFailure) && capturedOutput != nullptr)
    {
        std::string const failedTarget
            = (execFailure.candidateIdx < candidates.size() && !(searchedPath && execFailure.errnum == ENOENT))
            ? candidates[execFailure.candidateIdx]
            : command[0];
        std::string const launchErr = (execFailure.candidateIdx < candidates.size())
            ? ("failed to execute '" + failedTarget + "': " + std::strerror(execFailure.errnum))
            : ("failed to launch '" + command[0] + "': " + std::strerror(execFailure.errnum));
        if (capturedOutput->empty())
        {
            *capturedOutput = launchErr;
        }
        else
        {
            *capturedOutput += "\n" + launchErr;
        }
    }

    if (WIFEXITED(status))
    {
        return WEXITSTATUS(status);
    }
    return -1;
}
#endif

} // namespace common

TRTLLM_NAMESPACE_END
