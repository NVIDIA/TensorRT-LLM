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

#if defined(TRTLLM_TEST_HAS_FMHA_INTERFACE)
#include <cuda.h>

#include "FmhaInterface.h"
#endif

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <climits>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <memory>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#endif

namespace fs = std::filesystem;
using namespace tensorrt_llm::common;

namespace
{

class ScopedCurrentPath
{
public:
    explicit ScopedCurrentPath(fs::path const& targetDir)
        : mOriginalPath(fs::current_path())
    {
        fs::current_path(targetDir);
    }

    ~ScopedCurrentPath()
    {
        std::error_code errorCode;
        fs::current_path(mOriginalPath, errorCode);
    }

    ScopedCurrentPath(ScopedCurrentPath const&) = delete;
    ScopedCurrentPath& operator=(ScopedCurrentPath const&) = delete;

private:
    fs::path mOriginalPath;
};

#if !defined(_WIN32)
class ScopedEnvVar
{
public:
    ScopedEnvVar(std::string name, std::string const& newValue)
        : mName(std::move(name))
    {
        char const* existing = std::getenv(mName.c_str());
        if (existing != nullptr)
        {
            mHadOriginal = true;
            mOriginalValue = existing;
        }
        setenv(mName.c_str(), newValue.c_str(), 1);
    }

    ~ScopedEnvVar()
    {
        if (mHadOriginal)
        {
            setenv(mName.c_str(), mOriginalValue.c_str(), 1);
        }
        else
        {
            unsetenv(mName.c_str());
        }
    }

    ScopedEnvVar(ScopedEnvVar const&) = delete;
    ScopedEnvVar& operator=(ScopedEnvVar const&) = delete;

private:
    std::string mName;
    bool mHadOriginal{false};
    std::string mOriginalValue;
};

class ScopedDlHandle
{
public:
    explicit ScopedDlHandle(void* handle) noexcept
        : mHandle(handle)
    {
    }

    ~ScopedDlHandle()
    {
        if (mHandle != nullptr)
        {
            dlclose(mHandle);
        }
    }

    ScopedDlHandle(ScopedDlHandle const&) = delete;
    ScopedDlHandle& operator=(ScopedDlHandle const&) = delete;

    [[nodiscard]] void* get() const noexcept
    {
        return mHandle;
    }

private:
    void* mHandle{nullptr};
};

using ResolvePkgFn = int (*)(char*, std::size_t);
using ResolveDeepGemmFn = int (*)(int, char*, std::size_t);
using GetFmhaExecFn = int (*)(char const*, char const*, char*, std::size_t);

void writeExecutableScript(fs::path const& scriptPath, std::string const& content)
{
    fs::create_directories(scriptPath.parent_path());
    std::ofstream stream(scriptPath);
    ASSERT_TRUE(stream.good()) << "Failed to write script: " << scriptPath;
    stream << content;
    stream.close();
    ASSERT_EQ(chmod(scriptPath.c_str(), 0755), 0) << "Failed to chmod script: " << scriptPath;
}
#endif

void touchFile(fs::path const& filePath)
{
    fs::create_directories(filePath.parent_path());
    std::ofstream stream(filePath);
    ASSERT_TRUE(stream.good()) << "Failed to create test file: " << filePath;
}

void createValidFmhaHeaderDir(fs::path const& dirPath)
{
    touchFile(dirPath / "KernelParams.h");
    touchFile(dirPath / "KernelParamsDecl.h");
}

class PackageLocationTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        auto const now = std::chrono::steady_clock::now().time_since_epoch().count();
        std::mt19937_64 rng(static_cast<std::uint64_t>(now) ^ std::random_device{}());
        for (int attempt = 0; attempt < 32; ++attempt)
        {
            auto const candidate = fs::temp_directory_path()
                / ("trtllm_pkg_loc_test_" + std::to_string(now) + "_" + std::to_string(rng()));
            std::error_code errorCode;
            if (fs::create_directories(candidate, errorCode) && !errorCode)
            {
                std::error_code canonicalErr;
                auto const canonicalCandidate = fs::canonical(candidate, canonicalErr);
                mTempDir = (!canonicalErr && !canonicalCandidate.empty()) ? canonicalCandidate : candidate;
                break;
            }
        }
        ASSERT_FALSE(mTempDir.empty()) << "Failed to create temporary directory for PackageLocationTest";
        ASSERT_TRUE(mTempDir.is_absolute()) << "Temporary directory must be absolute: " << mTempDir;
    }

    void TearDown() override
    {
        if (!mTempDir.empty() && mTempDir.is_absolute())
        {
            std::error_code errorCode;
            fs::remove_all(mTempDir, errorCode);
        }
    }

    [[nodiscard]] fs::path const& tempDir() const noexcept
    {
        return mTempDir;
    }

#if !defined(_WIN32)
    [[nodiscard]] fs::path getProbeLibPath() const
    {
        auto const selfPath = getLoadedLibraryPath();
        if (!selfPath.has_value())
        {
            return {};
        }
        return selfPath->parent_path() / "libpackageLocationProbeLib.so";
    }
#endif

private:
    fs::path mTempDir;
};

TEST_F(PackageLocationTest, LoadedLibraryPathResolvesExistingBinary)
{
    auto const libPath = getLoadedLibraryPath();
    ASSERT_TRUE(libPath.has_value());
    EXPECT_FALSE(libPath->empty());
    EXPECT_TRUE(libPath->is_absolute());
    EXPECT_TRUE(fs::exists(*libPath));
}

TEST_F(PackageLocationTest, FindsWheelInstallFromLibraryPath)
{
    auto const sitePackages = tempDir() / "venv" / "lib" / "python3.12" / "site-packages";
    auto const pkgDir = sitePackages / "tensorrt_llm";
    auto const libFile = pkgDir / "libs" / "libtensorrt_llm.so";
    fs::create_directories(pkgDir / "include" / "deep_gemm");
    fs::create_directories(pkgDir / "include" / "cuda" / "include");
    touchFile(libFile);

    auto const result = findPackageLocationFromModulePath(libFile);
    ASSERT_TRUE(result.found());
    EXPECT_EQ(result.packageDir, fs::canonical(pkgDir));
    EXPECT_EQ(result.parentDir, fs::canonical(sitePackages));
    EXPECT_FALSE(result.isEditable);

    auto const deepGemmNvrtc = resolveDeepGemmIncludeDirs(result, /*useNvcc=*/false);
    ASSERT_TRUE(deepGemmNvrtc.found());
    ASSERT_EQ(deepGemmNvrtc.includeDirs.size(), 2U);
    EXPECT_EQ(deepGemmNvrtc.includeDirs[0], fs::canonical(pkgDir) / "include");
    EXPECT_EQ(deepGemmNvrtc.includeDirs[1], fs::canonical(pkgDir) / "include" / "cuda" / "include");

    auto const deepGemmNvcc = resolveDeepGemmIncludeDirs(result, /*useNvcc=*/true);
    ASSERT_TRUE(deepGemmNvcc.found());
    ASSERT_EQ(deepGemmNvcc.includeDirs.size(), 1U);
    EXPECT_EQ(deepGemmNvcc.includeDirs[0], fs::canonical(pkgDir) / "include");
}

TEST_F(PackageLocationTest, FindsEditableInstallAndSymlinkedLibraries)
{
    auto const repoRoot = tempDir() / "repo";
    auto const pkgDir = repoRoot / "tensorrt_llm";
    auto const buildLib = repoRoot / "cpp" / "build" / "tensorrt_llm" / "libtensorrt_llm.so";
    auto const linkedLib = pkgDir / "libs" / "libtensorrt_llm.so";

    fs::create_directories(pkgDir / "include" / "deep_gemm");
    fs::create_directories(pkgDir / "libs");
    touchFile(buildLib);
    fs::create_symlink(buildLib, linkedLib);

    auto const fromSymlink = findPackageLocationFromModulePath(linkedLib);
    ASSERT_TRUE(fromSymlink.found());
    EXPECT_EQ(fromSymlink.packageDir, fs::canonical(pkgDir));
    EXPECT_EQ(fromSymlink.parentDir, fs::canonical(repoRoot));
    EXPECT_TRUE(fromSymlink.isEditable);

    auto const fromBuildTree = findPackageLocationFromModulePath(buildLib);
    ASSERT_TRUE(fromBuildTree.found());
    EXPECT_EQ(fromBuildTree.packageDir, fs::canonical(pkgDir));
    EXPECT_EQ(fromBuildTree.parentDir, fs::canonical(repoRoot));
    EXPECT_TRUE(fromBuildTree.isEditable);
}

TEST_F(PackageLocationTest, ResolvesExternalSymlinkPointingIntoWheel)
{
    auto const sitePackages = tempDir() / "env" / "site-packages";
    auto const pkgDir = sitePackages / "tensorrt_llm";
    auto const realLib = pkgDir / "libs" / "libtensorrt_llm.so";
    auto const externalLink = tempDir() / "external" / "libtensorrt_llm.so";

    fs::create_directories(pkgDir / "include" / "deep_gemm");
    touchFile(realLib);
    fs::create_directories(externalLink.parent_path());
    fs::create_symlink(realLib, externalLink);

    auto const result = findPackageLocationFromModulePath(externalLink);
    ASSERT_TRUE(result.found());
    EXPECT_EQ(result.packageDir, fs::canonical(pkgDir));
    EXPECT_FALSE(result.isEditable);
}

TEST_F(PackageLocationTest, RejectsRelativeMissingAndNonBuildCheckoutPaths)
{
    auto const checkout = tempDir() / "checkout";
    auto const checkoutPkg = checkout / "tensorrt_llm";
    fs::create_directories(checkout / "cpp");
    fs::create_directories(checkoutPkg / "include" / "deep_gemm");
    fs::create_directories(checkoutPkg / "libs");

    {
        ScopedCurrentPath cwdGuard(checkoutPkg / "libs");
        auto const relativeResult = findPackageLocationFromModulePath("./libunrelated.so");
        EXPECT_FALSE(relativeResult.found());
        EXPECT_NE(relativeResult.detail.find("relative"), std::string::npos);
    }

    auto const missingAbsResult = findPackageLocationFromModulePath(checkoutPkg / "libs" / "libdoes_not_exist.so");
    EXPECT_FALSE(missingAbsResult.found());
    EXPECT_NE(missingAbsResult.detail.find("does not exist"), std::string::npos);

    auto const standaloneInCheckout = checkout / "standalone" / "libprobe.so";
    touchFile(standaloneInCheckout);
    auto const standaloneResult = findPackageLocationFromModulePath(standaloneInCheckout);
    EXPECT_FALSE(standaloneResult.found());
}

TEST_F(PackageLocationTest, MissingIncludeDirReportsExactPathWithoutEscapingPackage)
{
    auto const repoRoot = tempDir() / "repo";
    fs::create_directories(repoRoot / "cpp");
    fs::create_directories(repoRoot / "tensorrt_llm" / "include" / "deep_gemm");

    auto const brokenPkg = repoRoot / "nested_venv" / "site-packages" / "tensorrt_llm";
    auto const brokenLib = brokenPkg / "libs" / "libtensorrt_llm.so";
    touchFile(brokenLib);
    touchFile(brokenPkg / "__init__.py");

    auto const pkgResult = findPackageLocationFromModulePath(brokenLib);
    ASSERT_TRUE(pkgResult.found());
    EXPECT_EQ(pkgResult.packageDir, fs::canonical(brokenPkg));
    EXPECT_FALSE(pkgResult.isEditable);

    auto const deepGemm = resolveDeepGemmIncludeDirs(pkgResult, /*useNvcc=*/false);
    EXPECT_FALSE(deepGemm.found());
    EXPECT_NE(
        deepGemm.errorDetail.find((fs::canonical(brokenPkg) / "include" / "deep_gemm").string()), std::string::npos);

    auto const fmha = resolveFmhaExecPath(pkgResult, "cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha",
        (repoRoot / "cpp" / "build" / "tensorrt_llm" / "kernels" / "trtllmGenKernels" / "fmha").string());
    EXPECT_FALSE(fmha.found());
    EXPECT_NE(fmha.errorDetail.find((fs::canonical(brokenPkg) / "include" / "trtllm_gen_kernels" / "fmha").string()),
        std::string::npos);
}

TEST_F(PackageLocationTest, UnrelatedModulePathReportsLookupFailure)
{
    auto const standaloneLib = tempDir() / "standalone" / "libcustom.so";
    touchFile(standaloneLib);

    auto const pkgResult = findPackageLocationFromModulePath(standaloneLib);
    EXPECT_FALSE(pkgResult.found());
    EXPECT_NE(pkgResult.detail.find("not inside a tensorrt_llm package directory"), std::string::npos);

    auto const deepGemm = resolveDeepGemmIncludeDirs(pkgResult, /*useNvcc=*/false);
    EXPECT_FALSE(deepGemm.found());
    EXPECT_NE(deepGemm.errorDetail.find("Failed to locate TensorRT-LLM package directory"), std::string::npos);

    auto const fmha = resolveFmhaExecPath(pkgResult, "cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha", "");
    EXPECT_FALSE(fmha.found());
    EXPECT_NE(fmha.errorDetail.find("failed to locate TensorRT-LLM package directory"), std::string::npos);
}

TEST_F(PackageLocationTest, ParsesPipShowOutputCorrectly)
{
    std::string const wheelOutput
        = "Name: tensorrt_llm\n"
          "Version: 1.4.0\n"
          "Location: /opt/venv/lib/python3.12/site-packages  \r\n";
    auto const wheelResult = parsePipShowOutput(wheelOutput);
    ASSERT_TRUE(wheelResult.found());
    EXPECT_EQ(wheelResult.parentDir, fs::path("/opt/venv/lib/python3.12/site-packages"));
    EXPECT_EQ(wheelResult.packageDir, fs::path("/opt/venv/lib/python3.12/site-packages/tensorrt_llm"));
    EXPECT_FALSE(wheelResult.isEditable);

    std::string const editableOutput
        = "Name: tensorrt_llm\n"
          "Location: /opt/venv/lib/python3.12/site-packages\n"
          "Editable project location: /workspace/my repo/TensorRT-LLM\r\n";
    auto const editableResult = parsePipShowOutput(editableOutput);
    ASSERT_TRUE(editableResult.found());
    EXPECT_EQ(editableResult.parentDir, fs::path("/workspace/my repo/TensorRT-LLM"));
    EXPECT_EQ(editableResult.packageDir, fs::path("/workspace/my repo/TensorRT-LLM/tensorrt_llm"));
    EXPECT_TRUE(editableResult.isEditable);

    auto const emptyResult = parsePipShowOutput("");
    EXPECT_FALSE(emptyResult.found());
}

TEST_F(PackageLocationTest, ResolvesFmhaExecPathPrecedenceSkipsIncompleteDirsAndRecovers)
{
    auto const repoRoot = tempDir() / "repo";
    auto const buildRel = std::string("cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha");
    auto const buildFmhaDir = repoRoot / buildRel;
    auto const pkgDir = repoRoot / "tensorrt_llm";
    auto const pkgFmhaDir = pkgDir / "include" / "trtllm_gen_kernels" / "fmha";

    PackageLocationResult editablePkg;
    editablePkg.packageDir = pkgDir;
    editablePkg.parentDir = repoRoot;
    editablePkg.isEditable = true;

    fs::create_directories(buildFmhaDir);
    fs::create_directories(pkgFmhaDir);
    auto const emptyResult = resolveFmhaExecPath(editablePkg, buildRel, buildFmhaDir.string());
    EXPECT_FALSE(emptyResult.found());
    EXPECT_NE(emptyResult.errorDetail.find(buildFmhaDir.string()), std::string::npos);
    EXPECT_NE(emptyResult.errorDetail.find(pkgFmhaDir.string()), std::string::npos);

    createValidFmhaHeaderDir(pkgFmhaDir);
    auto const fallbackToPackaged = resolveFmhaExecPath(editablePkg, buildRel, buildFmhaDir.string());
    ASSERT_TRUE(fallbackToPackaged.found());
    EXPECT_EQ(fallbackToPackaged.execPath, (pkgFmhaDir / "numb").string());

    createValidFmhaHeaderDir(buildFmhaDir);
    auto const editableBuildResult = resolveFmhaExecPath(editablePkg, buildRel, buildFmhaDir.string());
    ASSERT_TRUE(editableBuildResult.found());
    EXPECT_EQ(editableBuildResult.execPath, (buildFmhaDir / "numb").string());

    PackageLocationResult wheelPkg;
    wheelPkg.packageDir = pkgDir;
    wheelPkg.parentDir = repoRoot;
    wheelPkg.isEditable = false;
    auto const wheelResult = resolveFmhaExecPath(wheelPkg, buildRel, "");
    ASSERT_TRUE(wheelResult.found());
    EXPECT_EQ(wheelResult.execPath, (pkgFmhaDir / "numb").string());
}

#if !defined(_WIN32)
TEST_F(PackageLocationTest, RealLoaderResolvesSymlinkBeforeDotDot)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    // Set up two distinct installations whose libprobe.so entries both symlink to one
    // external copy outside either package, so the canonical target cannot select realPkg
    // and lexical `..` would select decoyPkg (same inode). Only POSIX symlink-before-`..`
    // resolves decoyBase/alias/../tensorrt_llm/libs/libprobe.so to realBase/a/tensorrt_llm.
    auto const externalLib = tempDir() / "external_shared" / "libdotdot_shared.so";
    fs::create_directories(externalLib.parent_path());
    fs::copy_file(probeSource, externalLib);

    auto const realBase = tempDir() / "real_base" / "a";
    auto const realTargetDir = realBase / "b";
    auto const realPkg = realBase / "tensorrt_llm";
    auto const realLib = realPkg / "libs" / "libprobe.so";
    fs::create_directories(realTargetDir);
    fs::create_directories(realPkg / "include" / "deep_gemm");
    fs::create_directories(realLib.parent_path());
    fs::create_symlink(externalLib, realLib);

    auto const decoyBase = tempDir() / "decoy_base";
    auto const decoyPkg = decoyBase / "tensorrt_llm";
    auto const decoyLib = decoyPkg / "libs" / "libprobe.so";
    fs::create_directories(decoyPkg / "include" / "deep_gemm");
    fs::create_directories(decoyLib.parent_path());
    fs::create_symlink(externalLib, decoyLib);
    fs::create_symlink(realTargetDir, decoyBase / "alias");

    auto const loaderPath = decoyBase / "alias" / ".." / "tensorrt_llm" / "libs" / "libprobe.so";
    ScopedDlHandle handle(dlopen(loaderPath.c_str(), RTLD_NOW | RTLD_LOCAL));
    ASSERT_NE(handle.get(), nullptr) << dlerror();
    auto resolveFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeResolvePackageLocation"));
    ASSERT_NE(resolveFn, nullptr);

    std::array<char, 2048> buffer{};
    int const found = resolveFn(buffer.data(), buffer.size());
    EXPECT_EQ(found, 1) << buffer.data();
    EXPECT_EQ(fs::path(buffer.data()), fs::canonical(realPkg));
}

TEST_F(PackageLocationTest, RealLoaderRelativeSymlinkToExternalBuildAndChdirSafety)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    // Case 1: Editable checkout whose tensorrt_llm/libs/libprobe.so symlinks into an external
    // build directory outside the checkout, loaded via relative path without changing CWD.
    auto const externalBuild = tempDir() / "external-cpp-build";
    auto const externalLib = externalBuild / "libext_probe.so";
    fs::create_directories(externalBuild);
    fs::copy_file(probeSource, externalLib);

    auto const editableRepo = tempDir() / "editable_repo";
    auto const editablePkg = editableRepo / "tensorrt_llm";
    fs::create_directories(editableRepo / "cpp");
    fs::create_directories(editablePkg / "include" / "deep_gemm");
    fs::create_directories(editablePkg / "libs");
    fs::create_symlink(externalLib, editablePkg / "libs" / "libext_probe.so");

    {
        ScopedCurrentPath cwdGuard(editableRepo);
        ScopedDlHandle handle(dlopen("tensorrt_llm/libs/libext_probe.so", RTLD_NOW | RTLD_LOCAL));
        ASSERT_NE(handle.get(), nullptr) << dlerror();
        auto resolveFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeResolvePackageLocation"));
        ASSERT_NE(resolveFn, nullptr);

        std::array<char, 2048> buffer{};
        int const found = resolveFn(buffer.data(), buffer.size());
        EXPECT_EQ(found, 1) << buffer.data();
        EXPECT_EQ(fs::path(buffer.data()), fs::canonical(editablePkg));
    }

    // Case 2: Standalone library loaded via relative path inside a checkout's non-build subdir,
    // followed by chdir into another checkout, must NOT select either checkout.
    auto const standaloneDir = editableRepo / "standalone";
    auto const standaloneLib = standaloneDir / "libstandalone_probe.so";
    fs::create_directories(standaloneDir);
    fs::copy_file(probeSource, standaloneLib);

    auto const otherRepo = tempDir() / "other_repo";
    fs::create_directories(otherRepo / "cpp");
    fs::create_directories(otherRepo / "tensorrt_llm" / "include" / "deep_gemm");
    fs::create_directories(otherRepo / "tensorrt_llm" / "libs");

    {
        ScopedCurrentPath startCwd(standaloneDir);
        ScopedDlHandle handle(dlopen("./libstandalone_probe.so", RTLD_NOW | RTLD_LOCAL));
        ASSERT_NE(handle.get(), nullptr) << dlerror();
        auto resolveFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeResolvePackageLocation"));
        ASSERT_NE(resolveFn, nullptr);

        ScopedCurrentPath movedCwd(otherRepo / "tensorrt_llm" / "libs");
        std::array<char, 2048> buffer{};
        int const found = resolveFn(buffer.data(), buffer.size());
        EXPECT_EQ(found, 0) << "Unexpectedly resolved: " << buffer.data();
    }
}

TEST_F(PackageLocationTest, RealLoaderCachedFmhaCallerRecoversAfterBadPipAndIncompleteFirstCandidate)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    std::string const buildRel = "cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha";

    // Case 1: Standalone library falls back to pip. First pip returns a nonexistent location
    // (must NOT be cached as valid); updating pip to a valid location must recover on retry.
    auto const fakeBin = tempDir() / "fake_bin_pip";
    auto const pipScript = fakeBin / "pip";
    auto const badSite = tempDir() / "nonexistent_site";
    auto const validSite = tempDir() / "valid_site";
    auto const validFmhaDir = validSite / "tensorrt_llm" / "include" / "trtllm_gen_kernels" / "fmha";
    createValidFmhaHeaderDir(validFmhaDir);

    auto const standaloneLib = tempDir() / "standalone_fmha" / "libfmha_pip_probe.so";
    fs::create_directories(standaloneLib.parent_path());
    fs::copy_file(probeSource, standaloneLib);

    writeExecutableScript(
        pipScript, "#!/bin/sh\necho 'Name: tensorrt_llm'\necho 'Location: " + badSite.string() + "'\n");
    {
        ScopedEnvVar pathGuard("PATH", fakeBin.string());
        ScopedDlHandle handle(dlopen(standaloneLib.c_str(), RTLD_NOW | RTLD_LOCAL));
        ASSERT_NE(handle.get(), nullptr) << dlerror();
        auto fmhaFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle.get(), "probeGetFmhaExecPath"));
        ASSERT_NE(fmhaFn, nullptr);

        std::array<char, 4096> buffer{};
        int const firstOk = fmhaFn(buildRel.c_str(), "", buffer.data(), buffer.size());
        EXPECT_EQ(firstOk, 0);
        EXPECT_NE(std::string(buffer.data()).find(badSite.string()), std::string::npos);

        writeExecutableScript(
            pipScript, "#!/bin/sh\necho 'Name: tensorrt_llm'\necho 'Location: " + validSite.string() + "'\n");
        buffer.fill('\0');
        int const secondOk = fmhaFn(buildRel.c_str(), "", buffer.data(), buffer.size());
        EXPECT_EQ(secondOk, 1) << buffer.data();
        EXPECT_EQ(std::string(buffer.data()), (validFmhaDir / "numb").string());
    }

    // Case 2: Editable checkout with empty build dir and empty packaged dir fails first;
    // restoring headers only in packaged dir (leaving build dir empty) recovers and skips
    // the incomplete first candidate in the same loaded library instance.
    auto const failBin = tempDir() / "fake_bin_fail";
    writeExecutableScript(failBin / "pip", "#!/bin/sh\nexit 1\n");
    auto const fmhaRepo = tempDir() / "fmha_repo";
    auto const emptyBuildDir = fmhaRepo / buildRel;
    auto const pkgFmhaDir = fmhaRepo / "tensorrt_llm" / "include" / "trtllm_gen_kernels" / "fmha";
    auto const repoLib = fmhaRepo / "tensorrt_llm" / "libs" / "libfmha_recovery_probe.so";
    fs::create_directories(emptyBuildDir);
    fs::create_directories(pkgFmhaDir);
    fs::create_directories(repoLib.parent_path());
    fs::copy_file(probeSource, repoLib);

    {
        ScopedEnvVar pathGuard("PATH", failBin.string());
        ScopedDlHandle handle(dlopen(repoLib.c_str(), RTLD_NOW | RTLD_LOCAL));
        ASSERT_NE(handle.get(), nullptr) << dlerror();
        auto fmhaFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle.get(), "probeGetFmhaExecPath"));
        ASSERT_NE(fmhaFn, nullptr);

        std::array<char, 4096> buffer{};
        int const firstOk = fmhaFn(buildRel.c_str(), "", buffer.data(), buffer.size());
        EXPECT_EQ(firstOk, 0);
        EXPECT_NE(std::string(buffer.data()).find(fs::canonical(emptyBuildDir).string()), std::string::npos);
        EXPECT_NE(std::string(buffer.data()).find(fs::canonical(pkgFmhaDir).string()), std::string::npos);

        createValidFmhaHeaderDir(pkgFmhaDir);
        buffer.fill('\0');
        int const secondOk = fmhaFn(buildRel.c_str(), "", buffer.data(), buffer.size());
        EXPECT_EQ(secondOk, 1) << buffer.data();
        EXPECT_EQ(std::string(buffer.data()), (fs::canonical(pkgFmhaDir) / "numb").string());
    }
}

TEST_F(PackageLocationTest, RealLoaderSharedInodeRelativeLoadSurvivesChdirToOtherCheckout)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_shared";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    std::string const buildRel = "cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha";
    auto const sharedLib = tempDir() / "shared_build" / "libshared_probe.so";
    fs::create_directories(sharedLib.parent_path());
    fs::copy_file(probeSource, sharedLib);

    auto const checkoutA = tempDir() / "checkout_a";
    auto const checkoutB = tempDir() / "checkout_b";
    for (auto const& checkout : {checkoutA, checkoutB})
    {
        fs::create_directories(checkout / "cpp");
        fs::create_directories(checkout / "tensorrt_llm" / "include" / "deep_gemm");
        createValidFmhaHeaderDir(checkout / "tensorrt_llm" / "include" / "trtllm_gen_kernels" / "fmha");
        fs::create_directories(checkout / "tensorrt_llm" / "libs");
        fs::create_symlink(sharedLib, checkout / "tensorrt_llm" / "libs" / "libshared_probe.so");
    }

    ScopedCurrentPath cwdA(checkoutA);
    ScopedDlHandle handle(dlopen("tensorrt_llm/libs/libshared_probe.so", RTLD_NOW | RTLD_LOCAL));
    ASSERT_NE(handle.get(), nullptr) << dlerror();
    auto resolveFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeResolvePackageLocation"));
    auto fmhaFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle.get(), "probeGetFmhaExecPath"));
    ASSERT_NE(resolveFn, nullptr);
    ASSERT_NE(fmhaFn, nullptr);

    // Switch working directory to checkout B (which shares the exact same library inode)
    // BEFORE the first lookup: both package and FMHA lookups must stay bound to checkout A.
    ScopedCurrentPath cwdB(checkoutB);
    std::array<char, 2048> pkgBuf{};
    int const pkgFound = resolveFn(pkgBuf.data(), pkgBuf.size());
    EXPECT_EQ(pkgFound, 1) << pkgBuf.data();
    EXPECT_EQ(fs::path(pkgBuf.data()), fs::canonical(checkoutA) / "tensorrt_llm");

    std::array<char, 4096> fmhaBuf{};
    int const fmhaOk = fmhaFn(buildRel.c_str(), "", fmhaBuf.data(), fmhaBuf.size());
    EXPECT_EQ(fmhaOk, 1) << fmhaBuf.data();
    EXPECT_EQ(std::string(fmhaBuf.data()),
        (fs::canonical(checkoutA) / "tensorrt_llm" / "include" / "trtllm_gen_kernels" / "fmha" / "numb").string());
}

TEST_F(PackageLocationTest, RealLoaderAbsoluteSymlinkedLibsDirectory)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_libs_link";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    std::string const buildRel = "cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha";
    auto const externalLibs = tempDir() / "external_libs_dir";
    auto const realLib = externalLibs / "liblinked_dir_probe.so";
    fs::create_directories(externalLibs);
    fs::copy_file(probeSource, realLib);

    auto const rootD = tempDir() / "install_d";
    auto const pkgD = rootD / "tensorrt_llm";
    fs::create_directories(pkgD / "include" / "deep_gemm");
    createValidFmhaHeaderDir(pkgD / "include" / "trtllm_gen_kernels" / "fmha");
    fs::create_symlink(externalLibs, pkgD / "libs");

    auto const loadPath = pkgD / "libs" / "liblinked_dir_probe.so";
    ScopedDlHandle handle(dlopen(loadPath.c_str(), RTLD_NOW | RTLD_LOCAL));
    ASSERT_NE(handle.get(), nullptr) << dlerror();
    auto resolveFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeResolvePackageLocation"));
    auto fmhaFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle.get(), "probeGetFmhaExecPath"));
    ASSERT_NE(resolveFn, nullptr);
    ASSERT_NE(fmhaFn, nullptr);

    std::array<char, 2048> pkgBuf{};
    int const pkgFound = resolveFn(pkgBuf.data(), pkgBuf.size());
    EXPECT_EQ(pkgFound, 1) << pkgBuf.data();
    EXPECT_EQ(fs::path(pkgBuf.data()), fs::canonical(pkgD));

    std::array<char, 4096> fmhaBuf{};
    int const fmhaOk = fmhaFn(buildRel.c_str(), "", fmhaBuf.data(), fmhaBuf.size());
    EXPECT_EQ(fmhaOk, 1) << fmhaBuf.data();
    EXPECT_EQ(std::string(fmhaBuf.data()),
        (fs::canonical(pkgD) / "include" / "trtllm_gen_kernels" / "fmha" / "numb").string());
}

TEST_F(PackageLocationTest, RealLoaderLongOriginDirectoryDoesNotOverflow)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_long_origin";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    auto const longRoot = tempDir() / "long_origin_root";
    fs::create_directories(longRoot);
    auto const realLib = tempDir() / "liblong_origin_real.so";
    fs::copy_file(probeSource, realLib);

    std::string const segment(200U, 'd');
    constexpr int kDepth = 23; // 23 * 201 = 4623 bytes > PATH_MAX (4096)

    // Build and later tear down the >PATH_MAX directory tree step-by-step using
    // relative syscalls so no single syscall path exceeds PATH_MAX.
    int createdDepth = 0;
    bool createdPkgTree = false;
    auto cleanupDeepTree = [&]()
    {
        if (chdir(longRoot.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(segment.c_str()) != 0)
            {
                break;
            }
        }
        if (createdPkgTree && descended == createdDepth)
        {
            (void) unlink("tensorrt_llm/libs/liblong_origin_probe.so");
            (void) unlink("tensorrt_llm/include/deep_gemm/probe_header.cuh");
            (void) unlink("tensorrt_llm/include/cuda/include/probe_cuda.h");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
            (void) rmdir("tensorrt_llm/libs");
            (void) rmdir("tensorrt_llm/include/deep_gemm");
            (void) rmdir("tensorrt_llm/include/cuda/include");
            (void) rmdir("tensorrt_llm/include/cuda");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels/fmha");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels");
            (void) rmdir("tensorrt_llm/include");
            (void) rmdir("tensorrt_llm");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(segment.c_str());
        }
    };

    struct DeepTreeCleanupGuard
    {
        decltype(cleanupDeepTree)& cleanup;

        ~DeepTreeCleanupGuard()
        {
            cleanup();
        }
    };

    ScopedCurrentPath restoreCwd(longRoot);
    DeepTreeCleanupGuard const cleanupGuard{cleanupDeepTree};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(segment.c_str(), 0755), 0);
        ASSERT_EQ(chdir(segment.c_str()), 0);
        ++createdDepth;
    }
    ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/deep_gemm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/cuda", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/cuda/include", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels/fmha", 0755), 0);
    {
        std::ofstream dgHeader("tensorrt_llm/include/deep_gemm/probe_header.cuh");
        ASSERT_TRUE(dgHeader.good());
        dgHeader << "#pragma once\n__device__ inline int probe_dg_val() { return 42; }\n";
    }
    {
        std::ofstream cudaHeader("tensorrt_llm/include/cuda/include/probe_cuda.h");
        ASSERT_TRUE(cudaHeader.good());
        cudaHeader << "#pragma once\n#define PROBE_CUDA_OK 1\n";
    }
    {
        std::ofstream kpHeader("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
        ASSERT_TRUE(kpHeader.good());
        kpHeader << "// fmha kernel params\n";
    }
    {
        std::ofstream kpdHeader("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
        ASSERT_TRUE(kpdHeader.good());
        kpdHeader << "// fmha kernel params decl\n";
    }
    ASSERT_EQ(symlink(realLib.c_str(), "tensorrt_llm/libs/liblong_origin_probe.so"), 0);
    createdPkgTree = true;

    std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
    ASSERT_NE(cwdPtr, nullptr);
    std::string const deepCwd(cwdPtr.get());
    ASSERT_GT(deepCwd.size(), static_cast<std::size_t>(PATH_MAX));

    ScopedDlHandle handle(dlopen("tensorrt_llm/libs/liblong_origin_probe.so", RTLD_NOW | RTLD_LOCAL));
    ASSERT_NE(handle.get(), nullptr) << dlerror();

    // Leave the deep directory before querying the loaded path and resolving the package.
    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    auto loadedPathFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeGetLoadedLibraryPath"));
    auto resolvePkgFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeResolvePackageLocation"));
    auto resolveDgFn = reinterpret_cast<ResolveDeepGemmFn>(dlsym(handle.get(), "probeResolveDeepGemmIncludeDirs"));
    auto fmhaExecFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle.get(), "probeGetFmhaExecPath"));
    ASSERT_NE(loadedPathFn, nullptr);
    ASSERT_NE(resolvePkgFn, nullptr);
    ASSERT_NE(resolveDgFn, nullptr);
    ASSERT_NE(fmhaExecFn, nullptr);

    std::string const expectedPath = deepCwd + "/tensorrt_llm/libs/liblong_origin_probe.so";
    std::vector<char> pathBuf(expectedPath.size() + 64U, '\0');
    int const found = loadedPathFn(pathBuf.data(), pathBuf.size());
    EXPECT_EQ(found, 1);
    EXPECT_EQ(std::string(pathBuf.data()), expectedPath);

    std::string const expectedPkg = deepCwd + "/tensorrt_llm";
    std::vector<char> pkgBuf(expectedPkg.size() + 128U, '\0');
    int const pkgFound = resolvePkgFn(pkgBuf.data(), pkgBuf.size());
    EXPECT_EQ(pkgFound, 1) << pkgBuf.data();
    EXPECT_EQ(std::string(pkgBuf.data()), expectedPkg);

    // Verify DeepGEMM include paths are directly openable and usable by NVRTC after chdir.
    std::vector<char> dgBuf(expectedPkg.size() * 2U + 512U, '\0');
    int const dgFound = resolveDgFn(/*useNvcc=*/0, dgBuf.data(), dgBuf.size());
    ASSERT_EQ(dgFound, 1) << dgBuf.data();

    std::vector<std::string> dgDirs;
    {
        std::istringstream stream(dgBuf.data());
        std::string line;
        while (std::getline(stream, line))
        {
            if (!line.empty())
            {
                dgDirs.push_back(line);
            }
        }
    }
    ASSERT_EQ(dgDirs.size(), 2U);
    {
        std::ifstream dgIn(fs::path(dgDirs[0]) / "deep_gemm" / "probe_header.cuh");
        ASSERT_TRUE(dgIn.good()) << "Failed to open DeepGEMM header via " << dgDirs[0];
        std::ifstream cudaIn(fs::path(dgDirs[1]) / "probe_cuda.h");
        ASSERT_TRUE(cudaIn.good()) << "Failed to open CUDA header via " << dgDirs[1];
    }

    // Exercise real NVRTC compilation against the returned -I directories when libnvrtc is available.
    void* nvrtcLib = dlopen("libnvrtc.so", RTLD_LAZY | RTLD_LOCAL);
    if (nvrtcLib == nullptr)
    {
        nvrtcLib = dlopen("libnvrtc.so.13", RTLD_LAZY | RTLD_LOCAL);
    }
    if (nvrtcLib == nullptr)
    {
        nvrtcLib = dlopen("libnvrtc.so.12", RTLD_LAZY | RTLD_LOCAL);
    }
    if (nvrtcLib != nullptr)
    {
        struct ScopedNvrtcLib
        {
            void* lib;

            ~ScopedNvrtcLib()
            {
                if (lib != nullptr)
                {
                    dlclose(lib);
                }
            }
        } nvrtcGuard{nvrtcLib};

        using NvrtcProgram = void*;
        using CreateFn = int (*)(NvrtcProgram*, char const*, char const*, int, char const* const*, char const* const*);
        using CompileFn = int (*)(NvrtcProgram, int, char const* const*);
        using LogSizeFn = int (*)(NvrtcProgram, std::size_t*);
        using LogFn = int (*)(NvrtcProgram, char*);
        using DestroyFn = int (*)(NvrtcProgram*);

        auto createFn = reinterpret_cast<CreateFn>(dlsym(nvrtcLib, "nvrtcCreateProgram"));
        auto compileFn = reinterpret_cast<CompileFn>(dlsym(nvrtcLib, "nvrtcCompileProgram"));
        auto logSizeFn = reinterpret_cast<LogSizeFn>(dlsym(nvrtcLib, "nvrtcGetProgramLogSize"));
        auto logFn = reinterpret_cast<LogFn>(dlsym(nvrtcLib, "nvrtcGetProgramLog"));
        auto destroyFn = reinterpret_cast<DestroyFn>(dlsym(nvrtcLib, "nvrtcDestroyProgram"));
        ASSERT_NE(createFn, nullptr);
        ASSERT_NE(compileFn, nullptr);
        ASSERT_NE(destroyFn, nullptr);

        char const* src = R"(
#include <deep_gemm/probe_header.cuh>
#include <probe_cuda.h>
extern "C" __global__ void probe_kernel(int* out) { out[0] = probe_dg_val() + PROBE_CUDA_OK; }
)";
        NvrtcProgram prog = nullptr;
        ASSERT_EQ(createFn(&prog, src, "probe_long_origin.cu", 0, nullptr, nullptr), 0);
        std::string const opt0 = "-I" + dgDirs[0];
        std::string const opt1 = "-I" + dgDirs[1];
        std::array<char const*, 2> const opts = {opt0.c_str(), opt1.c_str()};
        int const compileRc = compileFn(prog, static_cast<int>(opts.size()), opts.data());
        std::string compileLog;
        if (compileRc != 0 && logSizeFn != nullptr && logFn != nullptr)
        {
            std::size_t logSize = 0U;
            if (logSizeFn(prog, &logSize) == 0 && logSize > 0U)
            {
                compileLog.resize(logSize);
                logFn(prog, compileLog.data());
            }
        }
        (void) destroyFn(&prog);
        EXPECT_EQ(compileRc, 0) << "NVRTC failed with long-origin include dirs: " << compileLog;
    }

    // Verify FMHA execPath is directly usable and its parent directory is accessible after chdir.
    std::vector<char> fmhaBuf(expectedPkg.size() + 256U, '\0');
    int const fmhaFound = fmhaExecFn("", "", fmhaBuf.data(), fmhaBuf.size());
    ASSERT_EQ(fmhaFound, 1) << fmhaBuf.data();
    fs::path const fmhaExecDir = fs::path(fmhaBuf.data()).parent_path();
    std::error_code dirError;
    EXPECT_TRUE(fs::is_directory(fmhaExecDir, dirError) && !dirError) << fmhaExecDir;
    {
        std::ifstream kpIn(fmhaExecDir / "KernelParams.h");
        ASSERT_TRUE(kpIn.good()) << "Failed to open KernelParams.h via " << fmhaExecDir;
        std::ifstream kpdIn(fmhaExecDir / "KernelParamsDecl.h");
        ASSERT_TRUE(kpdIn.good()) << "Failed to open KernelParamsDecl.h via " << fmhaExecDir;
    }
}

TEST_F(PackageLocationTest, MainExecutableIgnoresSpoofedArgv0)
{
    if (char const* expectedPkgEnv = std::getenv("TRTLLM_TEST_EXPECT_MAIN_EXE_PKG"))
    {
        auto const resolved = resolveTensorrtLlmPackageLocation();
        ASSERT_TRUE(resolved.found()) << resolved.detail;
        EXPECT_EQ(resolved.packageDir, fs::path(expectedPkgEnv));
        auto const deepGemm = resolveDeepGemmIncludeDirs(resolved, /*useNvcc=*/false);
        EXPECT_TRUE(deepGemm.found()) << deepGemm.errorDetail;
        if (char const* sentinelEnv = std::getenv("TRTLLM_TEST_MAIN_EXE_SENTINEL"))
        {
            std::ofstream sentinelOut(sentinelEnv);
            ASSERT_TRUE(sentinelOut.good());
            sentinelOut << "ran";
        }
        return;
    }

    auto const selfExe = getLoadedLibraryPath();
    ASSERT_TRUE(selfExe.has_value());
    ASSERT_TRUE(fs::exists(*selfExe));

    auto const fakeBin = tempDir() / "fake_bin_argv0";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");

    auto const pkgA = tempDir() / "install_a" / "tensorrt_llm";
    auto const exeA = pkgA / "libs" / "probe_main_exe";
    fs::create_directories(pkgA / "libs");
    fs::create_directories(pkgA / "include" / "deep_gemm");
    fs::copy_file(*selfExe, exeA, fs::copy_options::overwrite_existing);
    ASSERT_EQ(chmod(exeA.c_str(), 0755), 0);

    auto const pkgB = tempDir() / "install_b" / "tensorrt_llm";
    auto const decoyFileB = pkgB / "libs" / "not_an_executable.txt";
    fs::create_directories(pkgB / "libs");
    fs::create_directories(pkgB / "include" / "deep_gemm");
    {
        std::ofstream decoyOut(decoyFileB);
        ASSERT_TRUE(decoyOut.good());
        decoyOut << "decoy";
    }

    auto const sentinelFile = tempDir() / "argv0_child_ran.sentinel";
    auto const* testInfo = ::testing::UnitTest::GetInstance()->current_test_info();
    ASSERT_NE(testInfo, nullptr);

    std::string const expectedPkgA = fs::canonical(pkgA).string();
    std::string const exeAStr = exeA.string();
    std::string decoyBArg = decoyFileB.string();
    std::string filterArg = std::string("--gtest_filter=") + testInfo->test_suite_name() + "." + testInfo->name();

    pid_t const childPid = fork();
    ASSERT_GE(childPid, 0);
    if (childPid == 0)
    {
        unsetenv("GTEST_TOTAL_SHARDS");
        unsetenv("GTEST_SHARD_INDEX");
        setenv("PATH", fakeBin.c_str(), 1);
        setenv("TRTLLM_TEST_EXPECT_MAIN_EXE_PKG", expectedPkgA.c_str(), 1);
        setenv("TRTLLM_TEST_MAIN_EXE_SENTINEL", sentinelFile.c_str(), 1);
        char* const argv[] = {
            decoyBArg.data(),
            filterArg.data(),
            nullptr,
        };
        execv(exeAStr.c_str(), argv);
        _exit(127);
    }

    int status = 0;
    ASSERT_EQ(waitpid(childPid, &status, 0), childPid);
    ASSERT_TRUE(WIFEXITED(status)) << "Child terminated abnormally, status=" << status;
    EXPECT_EQ(WEXITSTATUS(status), 0);
    EXPECT_TRUE(fs::exists(sentinelFile)) << "Child gtest process did not execute the target test";
}

TEST_F(PackageLocationTest, ReleaseImageLibSymlinkFallsBackToCanonicalWheelPackage)
{
    auto const wheelPkg = tempDir() / "site-packages" / "tensorrt_llm";
    auto const wheelLib = wheelPkg / "libs" / "libtensorrt_llm.so";
    touchFile(wheelLib);
    fs::create_directories(wheelPkg / "include" / "deep_gemm");

    // Mirror Docker release image layout: /app/tensorrt_llm/include (C++ headers only, no deep_gemm)
    // and /app/tensorrt_llm/lib -> <site-packages>/tensorrt_llm/libs.
    auto const appDir = tempDir() / "app" / "tensorrt_llm";
    fs::create_directories(appDir / "include");
    fs::create_symlink(wheelPkg / "libs", appDir / "lib");

    auto const pkgResult = findPackageLocationFromModulePath(appDir / "lib" / "libtensorrt_llm.so");
    ASSERT_TRUE(pkgResult.found()) << pkgResult.detail;
    EXPECT_EQ(pkgResult.packageDir, fs::canonical(wheelPkg));
    EXPECT_FALSE(pkgResult.isEditable);

    auto const deepGemm = resolveDeepGemmIncludeDirs(pkgResult, /*useNvcc=*/false);
    ASSERT_TRUE(deepGemm.found()) << deepGemm.errorDetail;
    EXPECT_EQ(deepGemm.includeDirs.front(), fs::canonical(wheelPkg) / "include");
}

TEST_F(PackageLocationTest, NvrtcDeepGemmIncludeDirsRetainMissingCudaHeaderCandidateForRetry)
{
    auto const wheelPkg = tempDir() / "site-packages" / "tensorrt_llm";
    auto const wheelLib = wheelPkg / "libs" / "libtensorrt_llm.so";
    touchFile(wheelLib);
    fs::create_directories(wheelPkg / "include" / "deep_gemm");
    // Intentionally omit include/cuda/include before the first lookup.
    ASSERT_FALSE(fs::exists(wheelPkg / "include" / "cuda" / "include"));

    auto const pkgResult = findPackageLocationFromModulePath(wheelLib);
    ASSERT_TRUE(pkgResult.found()) << pkgResult.detail;

    auto const nvrtcDirs = resolveDeepGemmIncludeDirs(pkgResult, /*useNvcc=*/false);
    ASSERT_TRUE(nvrtcDirs.found()) << nvrtcDirs.errorDetail;
    ASSERT_EQ(nvrtcDirs.includeDirs.size(), 2U);
    EXPECT_EQ(nvrtcDirs.includeDirs[0], fs::canonical(wheelPkg) / "include");
    EXPECT_EQ(nvrtcDirs.includeDirs[1], fs::canonical(wheelPkg) / "include" / "cuda" / "include");

    auto const nvccDirs = resolveDeepGemmIncludeDirs(pkgResult, /*useNvcc=*/true);
    ASSERT_TRUE(nvccDirs.found()) << nvccDirs.errorDetail;
    ASSERT_EQ(nvccDirs.includeDirs.size(), 1U);
    EXPECT_EQ(nvccDirs.includeDirs[0], fs::canonical(wheelPkg) / "include");
}

TEST_F(PackageLocationTest, SearchOnlyAncestorDirectoryResolvesPackageAndHeaders)
{
    auto const searchOnlyDir = tempDir() / "search_only_ancestor";
    auto const wheelPkg = searchOnlyDir / "tensorrt_llm";
    auto const wheelLib = wheelPkg / "libs" / "libtensorrt_llm.so";
    auto const fmhaDir = wheelPkg / "include" / "trtllm_gen_kernels" / "fmha";
    touchFile(wheelLib);
    fs::create_directories(wheelPkg / "include" / "deep_gemm");
    touchFile(fmhaDir / "KernelParams.h");
    touchFile(fmhaDir / "KernelParamsDecl.h");

    struct RestorePermissionsGuard
    {
        fs::path dir;

        ~RestorePermissionsGuard()
        {
            (void) chmod(dir.c_str(), 0755);
        }
    } permGuard{searchOnlyDir};

    ASSERT_EQ(chmod(searchOnlyDir.c_str(), 0111), 0);

    auto const pkgResult = findPackageLocationFromModulePath(wheelLib);
    ASSERT_TRUE(pkgResult.found()) << pkgResult.detail;
    EXPECT_EQ(pkgResult.packageDir, fs::canonical(wheelPkg));

    auto const deepGemm = resolveDeepGemmIncludeDirs(pkgResult, /*useNvcc=*/false);
    ASSERT_TRUE(deepGemm.found()) << deepGemm.errorDetail;
    EXPECT_EQ(deepGemm.includeDirs.front(), fs::canonical(wheelPkg) / "include");

    auto const fmha = resolveFmhaExecPath(pkgResult, "cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha", "");
    ASSERT_TRUE(fmha.found()) << fmha.errorDetail;
    EXPECT_EQ(fmha.execPath, (fs::canonical(fmhaDir) / "numb").string());
}

TEST_F(PackageLocationTest, FmhaBuildSymlinkTrailingSlashToRegularFileFallsBackToPackaged)
{
    auto const repoRoot = tempDir() / "repo_trailing_slash";
    auto const pkgDir = repoRoot / "tensorrt_llm";
    auto const libFile = pkgDir / "libs" / "libtensorrt_llm.so";
    auto const buildRel = "cpp/build/tensorrt_llm/kernels/trtllmGenKernels/fmha";
    auto const buildFmhaDir = repoRoot / buildRel;
    auto const packagedFmhaDir = pkgDir / "include" / "trtllm_gen_kernels" / "fmha";

    touchFile(libFile);
    touchFile(buildFmhaDir / "plain.h");
    fs::create_symlink("plain.h/", buildFmhaDir / "KernelParams.h");
    touchFile(buildFmhaDir / "KernelParamsDecl.h");
    touchFile(packagedFmhaDir / "KernelParams.h");
    touchFile(packagedFmhaDir / "KernelParamsDecl.h");

    auto const pkgResult = findPackageLocationFromModulePath(libFile);
    ASSERT_TRUE(pkgResult.found()) << pkgResult.detail;
    EXPECT_TRUE(pkgResult.isEditable);

    auto const fmha = resolveFmhaExecPath(pkgResult, buildRel, buildFmhaDir.string());
    ASSERT_TRUE(fmha.found()) << fmha.errorDetail;
    EXPECT_EQ(fmha.execPath, (fs::canonical(packagedFmhaDir) / "numb").string());
}

TEST_F(PackageLocationTest, LongPathNvccSubprocessReadsHeaderWithoutLeakingFd)
{
    auto const root = tempDir() / "nvcc_subproc_root";
    fs::create_directories(root);

    // Part A: 3,650-byte ordinary path under PR_SET_DUMPABLE=0 stays directly usable by popen().
    // Part B: >PATH_MAX path under PR_SET_DUMPABLE=0 is readable by the scoped compiler child via
    // runCommandWithInheritedFds(), while an unrelated child does not inherit that directory's inode.
    auto const runCase = [&](std::string const& label, std::size_t targetDirLen, bool expectOrdinaryPath)
    {
        auto const caseRoot = root / label;
        fs::create_directories(caseRoot);
        ScopedCurrentPath restoreCwd(caseRoot);

        std::string const seg(180U, 'n');
        int depth = 0;
        while (true)
        {
            std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
            ASSERT_NE(cwdPtr, nullptr);
            if (std::string(cwdPtr.get()).size() >= targetDirLen)
            {
                break;
            }
            ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
            ASSERT_EQ(chdir(seg.c_str()), 0);
            ++depth;
        }

        auto cleanup = [&]()
        {
            if (chdir(caseRoot.c_str()) != 0)
            {
                return;
            }
            int descended = 0;
            for (; descended < depth; ++descended)
            {
                if (chdir(seg.c_str()) != 0)
                {
                    break;
                }
            }
            if (descended == depth)
            {
                (void) unlink("tensorrt_llm/libs/libtensorrt_llm.so");
                (void) unlink("tensorrt_llm/include/deep_gemm/probe.cuh");
                (void) rmdir("tensorrt_llm/libs");
                (void) rmdir("tensorrt_llm/include/deep_gemm");
                (void) rmdir("tensorrt_llm/include");
                (void) rmdir("tensorrt_llm");
            }
            for (int idx = descended; idx > 0; --idx)
            {
                if (chdir("..") != 0)
                {
                    break;
                }
                (void) rmdir(seg.c_str());
            }
        };
        struct CleanupGuard
        {
            decltype(cleanup)& fn;

            ~CleanupGuard()
            {
                fn();
            }
        } guard{cleanup};

        ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
        ASSERT_EQ(mkdir("tensorrt_llm/libs", 0755), 0);
        ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
        ASSERT_EQ(mkdir("tensorrt_llm/include/deep_gemm", 0755), 0);
        {
            std::ofstream libOut("tensorrt_llm/libs/libtensorrt_llm.so");
            ASSERT_TRUE(libOut.good());
        }
        {
            std::ofstream hdrOut("tensorrt_llm/include/deep_gemm/probe.cuh");
            ASSERT_TRUE(hdrOut.good());
            hdrOut << "NVCC_SUBPROC_OK_" << label << "\n";
        }
        struct stat incSt
        {
        };
        ASSERT_EQ(stat("tensorrt_llm/include", &incSt), 0);

        std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
        ASSERT_NE(cwdPtr, nullptr);
        fs::path const libPath = fs::path(cwdPtr.get()) / "tensorrt_llm" / "libs" / "libtensorrt_llm.so";
        ASSERT_EQ(chdir(tempDir().c_str()), 0);

        // Run in a forked child with PR_SET_DUMPABLE=0 so /proc/<parent>/fd is inaccessible.
        pid_t const child = fork();
        ASSERT_GE(child, 0);
        if (child == 0)
        {
#if defined(__linux__)
            if (prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0)
            {
                _exit(10);
            }
#endif
            auto const pkg = findPackageLocationFromModulePath(libPath);
            if (!pkg.found())
            {
                _exit(11);
            }
            auto const nvccDirs = resolveDeepGemmIncludeDirs(pkg, /*useNvcc=*/true);
            if (!nvccDirs.found() || nvccDirs.includeDirs.size() != 1U)
            {
                _exit(12);
            }

            std::string const expectedContent = "NVCC_SUBPROC_OK_" + label + "\n";
            std::string const headerPath = (nvccDirs.includeDirs[0] / "deep_gemm" / "probe.cuh").string();

            if (expectOrdinaryPath)
            {
                if (!nvccDirs.inheritedDirFds.empty())
                {
                    _exit(13);
                }
                std::string const readCmd = "cat '" + headerPath + "'";
                FILE* pipe = popen(readCmd.c_str(), "r");
                if (pipe == nullptr)
                {
                    _exit(14);
                }
                std::array<char, 128> buf{};
                std::string out;
                while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr)
                {
                    out += buf.data();
                }
                if (pclose(pipe) != 0 || out != expectedContent)
                {
                    _exit(15);
                }
                _exit(0);
            }

            // >PATH_MAX: compiler child launched with scoped descriptor handoff must read the header.
            std::string out;
            int const rc = runCommandWithInheritedFds({"/bin/cat", headerPath}, nvccDirs.inheritedDirFds, &out);
            if (rc != 0 || out != expectedContent)
            {
                _exit(16);
            }

            // An unrelated child must not inherit any descriptor pointing to include's (dev, ino).
            std::string const checkScript = "for f in /proc/self/fd/*; do stat -L -c '%d:%i' \"$f\" 2>/dev/null; done";
            FILE* unrelated = popen(checkScript.c_str(), "r");
            if (unrelated == nullptr)
            {
                _exit(17);
            }
            std::string const forbiddenKey = std::to_string(incSt.st_dev) + ":" + std::to_string(incSt.st_ino);
            std::array<char, 128> lineBuf{};
            bool leaked = false;
            while (std::fgets(lineBuf.data(), static_cast<int>(lineBuf.size()), unrelated) != nullptr)
            {
                std::string line(lineBuf.data());
                while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
                {
                    line.pop_back();
                }
                if (line == forbiddenKey)
                {
                    leaked = true;
                }
            }
            (void) pclose(unrelated);
            _exit(leaked ? 18 : 0);
        }

        int status = 0;
        ASSERT_EQ(waitpid(child, &status, 0), child);
        ASSERT_TRUE(WIFEXITED(status)) << "Child crashed for " << label;
        EXPECT_EQ(WEXITSTATUS(status), 0) << "Subprocess verification failed for " << label;
    };

    runCase("ordinary3650", 3600U, /*expectOrdinaryPath=*/true);
    runCase("overPathMax", 4300U, /*expectOrdinaryPath=*/false);
}

TEST_F(PackageLocationTest, FmhaInterfaceResolveExecDirPreservesShortReferenceNearPathMax)
{
    auto const root = tempDir() / "fmha_boundary_root";
    fs::create_directories(root);
    ScopedCurrentPath restoreCwd(root);

    std::string const seg(180U, 'm');
    int depth = 0;
    std::string finalPad;
    constexpr std::size_t kFmhaTailLen = 44U; // "/tensorrt_llm/include/trtllm_gen_kernels/fmha"
    constexpr std::size_t kTargetExecDirLen
        = 4088U;                              // < PATH_MAX (4096), but + "/KernelParamsDecl.h" (19) = 4107 > 4096

    auto cleanup = [&]()
    {
        if (chdir(root.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < depth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        bool enteredPad = false;
        if (!finalPad.empty() && chdir(finalPad.c_str()) == 0)
        {
            enteredPad = true;
        }
        if (descended == depth && (finalPad.empty() || enteredPad))
        {
            (void) unlink("tensorrt_llm/libs/libtensorrt_llm.so");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
            (void) rmdir("tensorrt_llm/libs");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels/fmha");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels");
            (void) rmdir("tensorrt_llm/include");
            (void) rmdir("tensorrt_llm");
        }
        if (enteredPad && chdir("..") == 0)
        {
            (void) rmdir(finalPad.c_str());
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    while (true)
    {
        std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
        ASSERT_NE(cwdPtr, nullptr);
        std::size_t const curLen = std::string(cwdPtr.get()).size();
        if (curLen + kFmhaTailLen + 185U >= kTargetExecDirLen)
        {
            if (curLen + kFmhaTailLen + 2U < kTargetExecDirLen)
            {
                std::size_t const padLen = kTargetExecDirLen - (curLen + kFmhaTailLen + 1U);
                finalPad.assign(padLen, 'p');
                ASSERT_EQ(mkdir(finalPad.c_str(), 0755), 0);
                ASSERT_EQ(chdir(finalPad.c_str()), 0);
            }
            break;
        }
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++depth;
    }

    ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels/fmha", 0755), 0);
    {
        std::ofstream libOut("tensorrt_llm/libs/libtensorrt_llm.so");
        ASSERT_TRUE(libOut.good());
    }
    {
        std::ofstream kpOut("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
        ASSERT_TRUE(kpOut.good());
        kpOut << "// kp\n";
    }
    {
        std::ofstream kpdOut("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
        ASSERT_TRUE(kpdOut.good());
        kpdOut << "// kpd\n";
    }

    std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
    ASSERT_NE(cwdPtr, nullptr);
    fs::path const baseDir(cwdPtr.get());
    fs::path const fullFmhaDir = baseDir / "tensorrt_llm" / "include" / "trtllm_gen_kernels" / "fmha";
    ASSERT_LT(fullFmhaDir.string().size(), static_cast<std::size_t>(PATH_MAX));
    ASSERT_GT((fullFmhaDir / "KernelParamsDecl.h").string().size(), static_cast<std::size_t>(PATH_MAX));

    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    // Confirm canonicalization of the directory itself succeeds while opening KernelParamsDecl.h through it fails.
    std::error_code canonEc;
    auto const canonicalFull = fs::canonical(fullFmhaDir, canonEc);
    ASSERT_FALSE(canonEc) << canonEc.message();
    {
        std::ifstream directFail(canonicalFull / "KernelParamsDecl.h");
        EXPECT_FALSE(directFail.good());
    }

    auto const pkg = findPackageLocationFromModulePath(baseDir / "tensorrt_llm" / "libs" / "libtensorrt_llm.so");
    ASSERT_TRUE(pkg.found()) << pkg.detail;
    auto const fmha = resolveFmhaExecPath(pkg, "", "");
    ASSERT_TRUE(fmha.found()) << fmha.errorDetail;
    fs::path const execDir = fs::path(fmha.execPath).parent_path();
    EXPECT_LT(execDir.string().size(), 256U);

#if defined(TRTLLM_TEST_HAS_FMHA_INTERFACE)
    std::string const resolvedByConsumer = fmha::FmhaInterface::resolveExecDir(execDir.string());
    EXPECT_LT(resolvedByConsumer.size(), 256U);
    std::ifstream kpdViaConsumer(fs::path(resolvedByConsumer) / "KernelParamsDecl.h");
    EXPECT_TRUE(kpdViaConsumer.good()) << "KernelParamsDecl.h unreadable through " << resolvedByConsumer;
#else
    std::ifstream kpdViaExecDir(execDir / "KernelParamsDecl.h");
    EXPECT_TRUE(kpdViaExecDir.good()) << "KernelParamsDecl.h unreadable through " << execDir;
#endif
}

TEST_F(PackageLocationTest, BoundaryLength4093AbsoluteAndRelativeLoadsResolveAndOpenHeaders)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_boundary";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    auto const root = tempDir() / "boundary_4093_root";
    fs::create_directories(root);
    ScopedCurrentPath restoreCwd(root);

    std::string const seg(180U, 'b');
    int depth = 0;
    std::string finalPad;
    constexpr std::size_t kLibTailLen = 37U; // "/tensorrt_llm/libs/libtensorrt_llm.so"
    constexpr std::size_t kTargetLibLen = 4093U;

    auto cleanup = [&]()
    {
        if (chdir(root.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < depth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        bool enteredPad = false;
        if (!finalPad.empty() && chdir(finalPad.c_str()) == 0)
        {
            enteredPad = true;
        }
        if (descended == depth && (finalPad.empty() || enteredPad))
        {
            (void) unlink("tensorrt_llm/libs/libtensorrt_llm.so");
            (void) unlink("tensorrt_llm/include/deep_gemm/fp8_gemm_impl.cuh");
            (void) rmdir("tensorrt_llm/libs");
            (void) rmdir("tensorrt_llm/include/deep_gemm");
            (void) rmdir("tensorrt_llm/include");
            (void) rmdir("tensorrt_llm");
        }
        if (enteredPad && chdir("..") == 0)
        {
            (void) rmdir(finalPad.c_str());
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    while (true)
    {
        std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
        ASSERT_NE(cwdPtr, nullptr);
        std::size_t const curLen = std::string(cwdPtr.get()).size();
        if (curLen + kLibTailLen + 185U >= kTargetLibLen)
        {
            if (curLen + kLibTailLen + 2U < kTargetLibLen)
            {
                std::size_t const padLen = kTargetLibLen - (curLen + kLibTailLen + 1U);
                finalPad.assign(padLen, 'q');
                ASSERT_EQ(mkdir(finalPad.c_str(), 0755), 0);
                ASSERT_EQ(chdir(finalPad.c_str()), 0);
            }
            break;
        }
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++depth;
    }

    ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/deep_gemm", 0755), 0);
    auto const realBoundaryLib = tempDir() / "libboundary_4093_real.so";
    fs::copy_file(probeSource, realBoundaryLib, fs::copy_options::overwrite_existing);
    ASSERT_EQ(symlink(realBoundaryLib.c_str(), "tensorrt_llm/libs/libtensorrt_llm.so"), 0);
    {
        std::ofstream hdr("tensorrt_llm/include/deep_gemm/fp8_gemm_impl.cuh");
        ASSERT_TRUE(hdr.good());
        hdr << "// boundary fp8 header\n";
    }

    std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
    ASSERT_NE(cwdPtr, nullptr);
    std::string const deepCwd(cwdPtr.get());
    std::string const absLib = deepCwd + "/tensorrt_llm/libs/libtensorrt_llm.so";
    std::string const expectedPkg = deepCwd + "/tensorrt_llm";
    ASSERT_EQ(absLib.size(), kTargetLibLen);
    ASSERT_GT((expectedPkg + "/include/deep_gemm/fp8_gemm_impl.cuh").size(), static_cast<std::size_t>(PATH_MAX));

    auto verifyLoaded = [&](char const* dlopenArg, char const* loadCwd)
    {
        ASSERT_EQ(chdir(loadCwd), 0);
        ScopedDlHandle handle(dlopen(dlopenArg, RTLD_NOW | RTLD_LOCAL));
        ASSERT_NE(handle.get(), nullptr) << dlerror();
        ASSERT_EQ(chdir(tempDir().c_str()), 0);

        auto resolvePkgFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeResolvePackageLocation"));
        auto resolveDgFn = reinterpret_cast<ResolveDeepGemmFn>(dlsym(handle.get(), "probeResolveDeepGemmIncludeDirs"));
        ASSERT_NE(resolvePkgFn, nullptr);
        ASSERT_NE(resolveDgFn, nullptr);

        std::vector<char> pkgBuf(expectedPkg.size() + 128U, '\0');
        ASSERT_EQ(resolvePkgFn(pkgBuf.data(), pkgBuf.size()), 1) << pkgBuf.data();
        EXPECT_EQ(std::string(pkgBuf.data()), expectedPkg);

        std::vector<char> dgBuf(4096U, '\0');
        ASSERT_EQ(resolveDgFn(/*useNvcc=*/0, dgBuf.data(), dgBuf.size()), 1) << dgBuf.data();
        std::istringstream stream(dgBuf.data());
        std::string firstDir;
        ASSERT_TRUE(static_cast<bool>(std::getline(stream, firstDir)));
        std::ifstream hdrIn(fs::path(firstDir) / "deep_gemm" / "fp8_gemm_impl.cuh");
        EXPECT_TRUE(hdrIn.good()) << "Failed to open fp8_gemm_impl.cuh via " << firstDir;
    };

    // 1. Absolute load at 4,093 bytes.
    verifyLoaded(absLib.c_str(), tempDir().c_str());

    // 2. Relative load from "/" (so relative path itself is 4,092 bytes).
    std::string const relFromRoot = absLib.substr(1U);
    verifyLoaded(relFromRoot.c_str(), "/");
}

TEST_F(PackageLocationTest, LongPathSymlinkDotDotPreservesPhysicalPackageIdentity)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_symlink_dotdot";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    auto const root = tempDir() / "long_dotdot_root";
    fs::create_directories(root);
    ScopedCurrentPath restoreCwd(root);

    std::string const seg(200U, 's');
    constexpr int kDepth = 23;
    int createdDepth = 0;
    bool createdTree = false;

    auto cleanup = [&]()
    {
        if (chdir(root.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (createdTree && descended == createdDepth)
        {
            (void) unlink("decoy/alias");
            (void) rmdir("decoy/tensorrt_llm/libs");
            (void) rmdir("decoy/tensorrt_llm/include");
            (void) rmdir("decoy/tensorrt_llm");
            (void) rmdir("decoy");
            (void) unlink("real_root/tensorrt_llm/libs/libdotdot_probe.so");
            (void) rmdir("real_root/tensorrt_llm/libs");
            (void) rmdir("real_root/tensorrt_llm/include/deep_gemm");
            (void) rmdir("real_root/tensorrt_llm/include");
            (void) rmdir("real_root/tensorrt_llm");
            (void) rmdir("real_root/sub");
            (void) rmdir("real_root");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }

    ASSERT_EQ(mkdir("decoy", 0755), 0);
    ASSERT_EQ(mkdir("decoy/tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("decoy/tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("decoy/tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("real_root", 0755), 0);
    ASSERT_EQ(mkdir("real_root/sub", 0755), 0);
    ASSERT_EQ(mkdir("real_root/tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("real_root/tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("real_root/tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("real_root/tensorrt_llm/include/deep_gemm", 0755), 0);
    auto const realDotDotLib = tempDir() / "libdotdot_real.so";
    fs::copy_file(probeSource, realDotDotLib, fs::copy_options::overwrite_existing);
    ASSERT_EQ(symlink(realDotDotLib.c_str(), "real_root/tensorrt_llm/libs/libdotdot_probe.so"), 0);
    ASSERT_EQ(symlink("../real_root/sub", "decoy/alias"), 0);
    createdTree = true;

    std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
    ASSERT_NE(cwdPtr, nullptr);
    std::string const deepCwd(cwdPtr.get());
    ASSERT_GT(deepCwd.size(), static_cast<std::size_t>(PATH_MAX));

    ScopedDlHandle handle(dlopen("decoy/alias/../tensorrt_llm/libs/libdotdot_probe.so", RTLD_NOW | RTLD_LOCAL));
    ASSERT_NE(handle.get(), nullptr) << dlerror();
    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    auto resolvePkgFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeResolvePackageLocation"));
    ASSERT_NE(resolvePkgFn, nullptr);

    std::string const expectedPkg = deepCwd + "/real_root/tensorrt_llm";
    std::vector<char> pkgBuf(expectedPkg.size() + 128U, '\0');
    ASSERT_EQ(resolvePkgFn(pkgBuf.data(), pkgBuf.size()), 1) << pkgBuf.data();
    EXPECT_EQ(std::string(pkgBuf.data()), expectedPkg);
}

TEST_F(PackageLocationTest, LongPathReleaseImageLibSymlinkAndDeepBuildTreeResolve)
{
    auto const root = tempDir() / "long_layouts_root";
    fs::create_directories(root);
    ScopedCurrentPath restoreCwd(root);

    std::string const seg(200U, 'l');
    constexpr int kDepth = 23;
    int createdDepth = 0;
    bool createdTree = false;

    auto cleanup = [&]()
    {
        if (chdir(root.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (createdTree && descended == createdDepth)
        {
            (void) unlink("app/tensorrt_llm/lib");
            (void) rmdir("app/tensorrt_llm/include");
            (void) rmdir("app/tensorrt_llm");
            (void) rmdir("app");
            (void) unlink("site-packages/tensorrt_llm/libs/libtensorrt_llm.so");
            (void) unlink("site-packages/tensorrt_llm/include/deep_gemm/probe.cuh");
            (void) rmdir("site-packages/tensorrt_llm/libs");
            (void) rmdir("site-packages/tensorrt_llm/include/deep_gemm");
            (void) rmdir("site-packages/tensorrt_llm/include");
            (void) rmdir("site-packages/tensorrt_llm");
            (void) rmdir("site-packages");
            (void) unlink("repo/cpp/build/d1/d2/d3/d4/d5/d6/d7/d8/libtensorrt_llm.so");
            (void) rmdir("repo/cpp/build/d1/d2/d3/d4/d5/d6/d7/d8");
            (void) rmdir("repo/cpp/build/d1/d2/d3/d4/d5/d6/d7");
            (void) rmdir("repo/cpp/build/d1/d2/d3/d4/d5/d6");
            (void) rmdir("repo/cpp/build/d1/d2/d3/d4/d5");
            (void) rmdir("repo/cpp/build/d1/d2/d3/d4");
            (void) rmdir("repo/cpp/build/d1/d2/d3");
            (void) rmdir("repo/cpp/build/d1/d2");
            (void) rmdir("repo/cpp/build/d1");
            (void) rmdir("repo/cpp/build");
            (void) rmdir("repo/cpp");
            (void) unlink("repo/tensorrt_llm/include/deep_gemm/probe.cuh");
            (void) rmdir("repo/tensorrt_llm/include/deep_gemm");
            (void) rmdir("repo/tensorrt_llm/include");
            (void) rmdir("repo/tensorrt_llm");
            (void) rmdir("repo");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }

    // 1. Release-image layout under >PATH_MAX prefix.
    ASSERT_EQ(mkdir("site-packages", 0755), 0);
    ASSERT_EQ(mkdir("site-packages/tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("site-packages/tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("site-packages/tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("site-packages/tensorrt_llm/include/deep_gemm", 0755), 0);
    {
        std::ofstream out("site-packages/tensorrt_llm/libs/libtensorrt_llm.so");
        ASSERT_TRUE(out.good());
    }
    {
        std::ofstream out("site-packages/tensorrt_llm/include/deep_gemm/probe.cuh");
        ASSERT_TRUE(out.good());
    }
    ASSERT_EQ(mkdir("app", 0755), 0);
    ASSERT_EQ(mkdir("app/tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("app/tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(symlink("../../site-packages/tensorrt_llm/libs", "app/tensorrt_llm/lib"), 0);

    // 2. Build-tree layout 8 directories below cpp/build under >PATH_MAX prefix.
    ASSERT_EQ(mkdir("repo", 0755), 0);
    ASSERT_EQ(mkdir("repo/cpp", 0755), 0);
    ASSERT_EQ(mkdir("repo/cpp/build", 0755), 0);
    ASSERT_EQ(mkdir("repo/cpp/build/d1", 0755), 0);
    ASSERT_EQ(mkdir("repo/cpp/build/d1/d2", 0755), 0);
    ASSERT_EQ(mkdir("repo/cpp/build/d1/d2/d3", 0755), 0);
    ASSERT_EQ(mkdir("repo/cpp/build/d1/d2/d3/d4", 0755), 0);
    ASSERT_EQ(mkdir("repo/cpp/build/d1/d2/d3/d4/d5", 0755), 0);
    ASSERT_EQ(mkdir("repo/cpp/build/d1/d2/d3/d4/d5/d6", 0755), 0);
    ASSERT_EQ(mkdir("repo/cpp/build/d1/d2/d3/d4/d5/d6/d7", 0755), 0);
    ASSERT_EQ(mkdir("repo/cpp/build/d1/d2/d3/d4/d5/d6/d7/d8", 0755), 0);
    {
        std::ofstream out("repo/cpp/build/d1/d2/d3/d4/d5/d6/d7/d8/libtensorrt_llm.so");
        ASSERT_TRUE(out.good());
    }
    ASSERT_EQ(mkdir("repo/tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("repo/tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("repo/tensorrt_llm/include/deep_gemm", 0755), 0);
    {
        std::ofstream out("repo/tensorrt_llm/include/deep_gemm/probe.cuh");
        ASSERT_TRUE(out.good());
    }
    createdTree = true;

    std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
    ASSERT_NE(cwdPtr, nullptr);
    fs::path const deepBase(cwdPtr.get());
    ASSERT_GT(deepBase.string().size(), static_cast<std::size_t>(PATH_MAX));

    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    auto const releasePkg
        = findPackageLocationFromModulePath(deepBase / "app" / "tensorrt_llm" / "lib" / "libtensorrt_llm.so");
    ASSERT_TRUE(releasePkg.found()) << releasePkg.detail;
    EXPECT_EQ(releasePkg.packageDir, deepBase / "site-packages" / "tensorrt_llm");
    auto const releaseDg = resolveDeepGemmIncludeDirs(releasePkg, /*useNvcc=*/false);
    ASSERT_TRUE(releaseDg.found()) << releaseDg.errorDetail;
    EXPECT_TRUE(std::ifstream(releaseDg.includeDirs[0] / "deep_gemm" / "probe.cuh").good());

    auto const buildPkg = findPackageLocationFromModulePath(deepBase / "repo" / "cpp" / "build" / "d1" / "d2" / "d3"
        / "d4" / "d5" / "d6" / "d7" / "d8" / "libtensorrt_llm.so");
    ASSERT_TRUE(buildPkg.found()) << buildPkg.detail;
    EXPECT_EQ(buildPkg.packageDir, deepBase / "repo" / "tensorrt_llm");
    EXPECT_TRUE(buildPkg.isEditable);
    auto const buildDg = resolveDeepGemmIncludeDirs(buildPkg, /*useNvcc=*/false);
    ASSERT_TRUE(buildDg.found()) << buildDg.errorDetail;
    EXPECT_TRUE(std::ifstream(buildDg.includeDirs[0] / "deep_gemm" / "probe.cuh").good());
}

TEST_F(PackageLocationTest, ForkedWorkerUsesCachedFmhaExecPathAfterParentExit)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_fork_fmha";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    auto const root = tempDir() / "fork_fmha_root";
    fs::create_directories(root);
    ScopedCurrentPath restoreCwd(root);

    std::string const seg(200U, 'w');
    constexpr int kDepth = 23;
    int createdDepth = 0;
    bool createdTree = false;
    auto cleanup = [&]()
    {
        if (chdir(root.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (createdTree && descended == createdDepth)
        {
            (void) unlink("tensorrt_llm/libs/libfork_probe.so");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
            (void) rmdir("tensorrt_llm/libs");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels/fmha");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels");
            (void) rmdir("tensorrt_llm/include");
            (void) rmdir("tensorrt_llm");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }
    ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels/fmha", 0755), 0);
    ASSERT_EQ(symlink(probeSource.c_str(), "tensorrt_llm/libs/libfork_probe.so"), 0);
    {
        std::ofstream f("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
        ASSERT_TRUE(f.good());
        f << "FORK_WORKER_OK\n";
    }
    {
        std::ofstream f("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
        ASSERT_TRUE(f.good());
        f << "// decl\n";
    }
    createdTree = true;

    int resultPipe[2] = {-1, -1};
    ASSERT_EQ(pipe(resultPipe), 0);

    // Intermediate parent caches getFmhaExecPath(), forks worker, and exits immediately.
    pid_t const midParent = fork();
    ASSERT_GE(midParent, 0);
    if (midParent == 0)
    {
        close(resultPipe[0]);
        void* handle = dlopen("tensorrt_llm/libs/libfork_probe.so", RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr || chdir(tempDir().c_str()) != 0)
        {
            _exit(20);
        }
        auto fmhaFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle, "probeGetFmhaExecPath"));
        if (fmhaFn == nullptr)
        {
            _exit(21);
        }
        std::array<char, 512> execBuf{};
        if (fmhaFn("", "", execBuf.data(), execBuf.size()) != 1)
        {
            _exit(22);
        }
        std::string const cachedExecDir = fs::path(execBuf.data()).parent_path().string();

        int parentGonePipe[2] = {-1, -1};
        if (pipe(parentGonePipe) != 0)
        {
            _exit(23);
        }
        pid_t const worker = fork();
        if (worker < 0)
        {
            _exit(24);
        }
        if (worker == 0)
        {
            close(parentGonePipe[1]);
            // Wait until midParent exits and closes parentGonePipe[1].
            char dummy = 0;
            while (read(parentGonePipe[0], &dummy, 1) > 0)
            {
            }
            close(parentGonePipe[0]);

            std::ifstream in(fs::path(cachedExecDir) / "KernelParams.h");
            std::string line;
            bool const ok = static_cast<bool>(std::getline(in, line)) && line == "FORK_WORKER_OK";
            char const byte = ok ? '1' : '0';
            (void) write(resultPipe[1], &byte, 1);
            close(resultPipe[1]);
            _exit(ok ? 0 : 25);
        }
        close(parentGonePipe[0]);
        close(resultPipe[1]);
        // Exit immediately so worker's original parent process is gone before worker reads KernelParams.h.
        _exit(0);
    }

    close(resultPipe[1]);
    int midStatus = 0;
    ASSERT_EQ(waitpid(midParent, &midStatus, 0), midParent);
    ASSERT_TRUE(WIFEXITED(midStatus));
    EXPECT_EQ(WEXITSTATUS(midStatus), 0);

    char workerByte = '0';
    ssize_t const n = read(resultPipe[0], &workerByte, 1);
    close(resultPipe[0]);
    EXPECT_EQ(n, 1);
    EXPECT_EQ(workerByte, '1') << "Forked worker could not read KernelParams.h after parent exited";
}

#if defined(TRTLLM_TEST_HAS_FMHA_INTERFACE)
TEST_F(PackageLocationTest, FmhaInterfaceResolveExecDirStaysPinnedWhenAliasRetargetedOrCwdChanges)
{
    auto const root = tempDir() / "fmha_pin_root";
    auto const installA = root / "install_a" / "fmha";
    auto const installB = root / "install_b" / "fmha";
    fs::create_directories(installA);
    fs::create_directories(installB);
    {
        std::ofstream f(installA / "KernelParams.h");
        f << "A\n";
    }
    {
        std::ofstream f(installA / "KernelParamsDecl.h");
        f << "INSTALL_A\n";
    }
    {
        std::ofstream f(installB / "KernelParams.h");
        f << "B\n";
    }
    {
        std::ofstream f(installB / "KernelParamsDecl.h");
        f << "INSTALL_B\n";
    }

    // 1. Mutable symlink alias retargeted after resolveExecDir().
    auto const alias = root / "active_fmha";
    fs::create_symlink(installA, alias);
    std::string const pinnedFromAlias = fmha::FmhaInterface::resolveExecDir(alias.string());
    fs::remove(alias);
    fs::create_symlink(installB, alias);
    {
        std::ifstream in(fs::path(pinnedFromAlias) / "KernelParamsDecl.h");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "INSTALL_A");
    }

    // 2. Relative input followed by chdir() to another directory containing a same-named subdir.
    auto const dir1 = root / "cwd1";
    auto const dir2 = root / "cwd2";
    fs::create_directories(dir1 / "rel_fmha");
    fs::create_directories(dir2 / "rel_fmha");
    {
        std::ofstream f(dir1 / "rel_fmha" / "KernelParamsDecl.h");
        f << "FROM_DIR1\n";
    }
    {
        std::ofstream f(dir2 / "rel_fmha" / "KernelParamsDecl.h");
        f << "FROM_DIR2\n";
    }
    {
        ScopedCurrentPath cwd1Guard(dir1);
        std::string const pinnedFromRel = fmha::FmhaInterface::resolveExecDir("rel_fmha");
        fs::current_path(dir2);
        std::ifstream in(fs::path(pinnedFromRel) / "KernelParamsDecl.h");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "FROM_DIR1");
    }

    // 3. Mutable symlink pointing to a 4,090-byte boundary install resolved via resolveFmhaExecPath + resolveExecDir.
    auto const deepRoot = root / "deep_alias_root";
    fs::create_directories(deepRoot);
    ScopedCurrentPath restoreCwd(deepRoot);
    std::string const seg(180U, 'a');
    int depth = 0;
    std::string pad;
    constexpr std::size_t kTail = 52U; // "/inst_a/tensorrt_llm/include/trtllm_gen_kernels/fmha"
    constexpr std::size_t kTarget = 4088U;
    auto cleanupDeep = [&]()
    {
        if (chdir(deepRoot.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < depth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        bool inPad = false;
        if (!pad.empty() && chdir(pad.c_str()) == 0)
        {
            inPad = true;
        }
        if (descended == depth && (pad.empty() || inPad))
        {
            for (char const* inst : {"inst_a", "inst_b"})
            {
                std::string const prefix(inst);
                (void) unlink((prefix + "/tensorrt_llm/libs/libtensorrt_llm.so").c_str());
                (void) unlink((prefix + "/tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h").c_str());
                (void) unlink((prefix + "/tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h").c_str());
                (void) rmdir((prefix + "/tensorrt_llm/libs").c_str());
                (void) rmdir((prefix + "/tensorrt_llm/include/trtllm_gen_kernels/fmha").c_str());
                (void) rmdir((prefix + "/tensorrt_llm/include/trtllm_gen_kernels").c_str());
                (void) rmdir((prefix + "/tensorrt_llm/include").c_str());
                (void) rmdir((prefix + "/tensorrt_llm").c_str());
                (void) rmdir(prefix.c_str());
            }
        }
        if (inPad && chdir("..") == 0)
        {
            (void) rmdir(pad.c_str());
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct DeepCleanupGuard
    {
        decltype(cleanupDeep)& fn;

        ~DeepCleanupGuard()
        {
            fn();
        }
    } deepGuard{cleanupDeep};

    while (true)
    {
        std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
        ASSERT_NE(cwdPtr, nullptr);
        std::size_t const curLen = std::string(cwdPtr.get()).size();
        if (curLen + kTail + 185U >= kTarget)
        {
            if (curLen + kTail + 2U < kTarget)
            {
                pad.assign(kTarget - (curLen + kTail + 1U), 'x');
                ASSERT_EQ(mkdir(pad.c_str(), 0755), 0);
                ASSERT_EQ(chdir(pad.c_str()), 0);
            }
            break;
        }
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++depth;
    }

    for (std::pair<char const*, char const*> const& spec :
        std::array<std::pair<char const*, char const*>, 2>{{{"inst_a", "DEEP_A"}, {"inst_b", "DEEP_B"}}})
    {
        std::string const pre(spec.first);
        ASSERT_EQ(mkdir(pre.c_str(), 0755), 0);
        ASSERT_EQ(mkdir((pre + "/tensorrt_llm").c_str(), 0755), 0);
        ASSERT_EQ(mkdir((pre + "/tensorrt_llm/libs").c_str(), 0755), 0);
        ASSERT_EQ(mkdir((pre + "/tensorrt_llm/include").c_str(), 0755), 0);
        ASSERT_EQ(mkdir((pre + "/tensorrt_llm/include/trtllm_gen_kernels").c_str(), 0755), 0);
        ASSERT_EQ(mkdir((pre + "/tensorrt_llm/include/trtllm_gen_kernels/fmha").c_str(), 0755), 0);
        {
            std::ofstream f(pre + "/tensorrt_llm/libs/libtensorrt_llm.so");
            ASSERT_TRUE(f.good());
        }
        {
            std::ofstream f(pre + "/tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
            ASSERT_TRUE(f.good());
            f << "// kp\n";
        }
        {
            std::ofstream f(pre + "/tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
            ASSERT_TRUE(f.good());
            f << spec.second << "\n";
        }
    }

    std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
    ASSERT_NE(cwdPtr, nullptr);
    fs::path const deepBase(cwdPtr.get());
    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    auto const deepAlias = root / "deep_active_pkg";
    fs::create_symlink(deepBase / "inst_a" / "tensorrt_llm", deepAlias);
    auto const pkgA = findPackageLocationFromModulePath(deepAlias / "libs" / "libtensorrt_llm.so");
    ASSERT_TRUE(pkgA.found()) << pkgA.detail;
    auto const fmhaA = resolveFmhaExecPath(pkgA, "", "");
    ASSERT_TRUE(fmhaA.found()) << fmhaA.errorDetail;
    std::string const pinnedDeepA
        = fmha::FmhaInterface::resolveExecDir(fs::path(fmhaA.execPath).parent_path().string());

    // Retarget the deployment alias to inst_b; pinnedDeepA must still read DEEP_A.
    fs::remove(deepAlias);
    fs::create_symlink(deepBase / "inst_b" / "tensorrt_llm", deepAlias);
    {
        std::ifstream in(fs::path(pinnedDeepA) / "KernelParamsDecl.h");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "DEEP_A");
    }
}
#endif

TEST_F(PackageLocationTest, FailedLookupsDoNotLeakFileDescriptors)
{
    auto const countOpenFds = []() -> int
    {
        DIR* dir = opendir("/proc/self/fd");
        if (dir == nullptr)
        {
            return -1;
        }
        int count = 0;
        while (dirent* ent = readdir(dir))
        {
            if (ent->d_name[0] != '.')
            {
                ++count;
            }
        }
        closedir(dir);
        return count;
    };

    auto const root = tempDir() / "fd_leak_root";
    fs::create_directories(root);
    ScopedCurrentPath restoreCwd(root);

    std::string const seg(200U, 'r');
    constexpr int kDepth = 23;
    int createdDepth = 0;
    auto cleanup = [&]()
    {
        if (chdir(root.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (descended == createdDepth)
        {
            (void) unlink("tensorrt_llm/libs/libtensorrt_llm.so");
            (void) rmdir("tensorrt_llm/libs");
            (void) rmdir("tensorrt_llm/include");
            (void) rmdir("tensorrt_llm");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }

    std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
    ASSERT_NE(cwdPtr, nullptr);
    fs::path const deepBase(cwdPtr.get());

    int const fdsBefore = countOpenFds();
    ASSERT_GT(fdsBefore, 0);

    // Replace the partial installation (missing deep_gemm and FMHA headers) 8 times and fail lookups each time.
    for (int iter = 0; iter < 8; ++iter)
    {
        ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
        ASSERT_EQ(mkdir("tensorrt_llm/libs", 0755), 0);
        ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
        {
            std::ofstream libOut("tensorrt_llm/libs/libtensorrt_llm.so");
            ASSERT_TRUE(libOut.good());
        }

        {
            auto const pkg
                = findPackageLocationFromModulePath(deepBase / "tensorrt_llm" / "libs" / "libtensorrt_llm.so");
            ASSERT_TRUE(pkg.found()) << pkg.detail;
            auto const dg = resolveDeepGemmIncludeDirs(pkg, /*useNvcc=*/false);
            EXPECT_FALSE(dg.found());
            auto const fmha = resolveFmhaExecPath(pkg, "", "");
            EXPECT_FALSE(fmha.found());
        }

        ASSERT_EQ(unlink("tensorrt_llm/libs/libtensorrt_llm.so"), 0);
        ASSERT_EQ(rmdir("tensorrt_llm/libs"), 0);
        ASSERT_EQ(rmdir("tensorrt_llm/include"), 0);
        ASSERT_EQ(rmdir("tensorrt_llm"), 0);
    }

    int const fdsAfter = countOpenFds();
    EXPECT_EQ(fdsAfter, fdsBefore) << "Failed lookups retained open descriptors";
}

TEST_F(PackageLocationTest, DeepRelativeLoadUnderSearchOnlyAncestorSurvivesGetcwdEacces)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_0111_deep";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    auto const root = tempDir() / "deep_0111_root";
    auto const lockedAncestor = root / "locked_0111";
    fs::create_directories(lockedAncestor);

    std::string const seg(200U, 'x');
    constexpr int kDepth = 23; // > PATH_MAX (4096) so getcwd() falls back to userspace readdir("..")
    int createdDepth = 0;
    bool createdTree = false;
    auto cleanup = [&]()
    {
        (void) chmod(lockedAncestor.c_str(), 0755);
        if (chdir(lockedAncestor.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (createdTree && descended == createdDepth)
        {
            (void) unlink("tensorrt_llm/libs/lib0111_probe.so");
            (void) unlink("tensorrt_llm/include/deep_gemm/probe.cuh");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
            (void) rmdir("tensorrt_llm/libs");
            (void) rmdir("tensorrt_llm/include/deep_gemm");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels/fmha");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels");
            (void) rmdir("tensorrt_llm/include");
            (void) rmdir("tensorrt_llm");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    ScopedCurrentPath restoreCwd(lockedAncestor);

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }
    ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/deep_gemm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels/fmha", 0755), 0);
    auto const real0111Lib = tempDir() / "lib0111_real.so";
    fs::copy_file(probeSource, real0111Lib, fs::copy_options::overwrite_existing);
    ASSERT_EQ(symlink(real0111Lib.c_str(), "tensorrt_llm/libs/lib0111_probe.so"), 0);
    {
        std::ofstream f("tensorrt_llm/include/deep_gemm/probe.cuh");
        ASSERT_TRUE(f.good());
        f << "DEEP_0111_DG_OK\n";
    }
    {
        std::ofstream f("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
        ASSERT_TRUE(f.good());
        f << "// kp\n";
    }
    {
        std::ofstream f("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
        ASSERT_TRUE(f.good());
        f << "DEEP_0111_FMHA_OK\n";
    }
    createdTree = true;

    // Lock the ancestor to mode 0111 (search-only) so getcwd() returns EACCES under non-root UID.
    ASSERT_EQ(chmod(lockedAncestor.c_str(), 0111), 0);
    if (geteuid() != 0)
    {
        std::unique_ptr<char, decltype(&std::free)> cwdCheck(getcwd(nullptr, 0), &std::free);
        EXPECT_EQ(cwdCheck, nullptr);
    }

    ScopedDlHandle handle(dlopen("tensorrt_llm/libs/lib0111_probe.so", RTLD_NOW | RTLD_LOCAL));
    ASSERT_NE(handle.get(), nullptr) << dlerror();
    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    auto resolvePkgFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeResolvePackageLocation"));
    auto resolveDgFn = reinterpret_cast<ResolveDeepGemmFn>(dlsym(handle.get(), "probeResolveDeepGemmIncludeDirs"));
    auto fmhaExecFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle.get(), "probeGetFmhaExecPath"));
    ASSERT_NE(resolvePkgFn, nullptr);
    ASSERT_NE(resolveDgFn, nullptr);
    ASSERT_NE(fmhaExecFn, nullptr);

    std::vector<char> pkgBuf(8192U, '\0');
    EXPECT_EQ(resolvePkgFn(pkgBuf.data(), pkgBuf.size()), 1) << pkgBuf.data();

    std::vector<char> dgBuf(8192U, '\0');
    ASSERT_EQ(resolveDgFn(/*useNvcc=*/0, dgBuf.data(), dgBuf.size()), 1) << dgBuf.data();
    {
        std::istringstream stream(dgBuf.data());
        std::string firstDir;
        ASSERT_TRUE(static_cast<bool>(std::getline(stream, firstDir)));
        std::ifstream in(fs::path(firstDir) / "deep_gemm" / "probe.cuh");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "DEEP_0111_DG_OK");
    }

    std::vector<char> fmhaBuf(8192U, '\0');
    ASSERT_EQ(fmhaExecFn("", "", fmhaBuf.data(), fmhaBuf.size()), 1) << fmhaBuf.data();
    {
        fs::path const fmhaDir = fs::path(fmhaBuf.data()).parent_path();
        std::ifstream in(fmhaDir / "KernelParamsDecl.h");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "DEEP_0111_FMHA_OK");
    }
}

TEST_F(PackageLocationTest, DeepAliasToShortInstallReturnsUsableShortHeaderPaths)
{
    auto const shortPkg = tempDir() / "short_real" / "tensorrt_llm";
    fs::create_directories(shortPkg / "libs");
    fs::create_directories(shortPkg / "include" / "deep_gemm");
    fs::create_directories(shortPkg / "include" / "trtllm_gen_kernels" / "fmha");
    touchFile(shortPkg / "libs" / "libtensorrt_llm.so");
    {
        std::ofstream f(shortPkg / "include" / "deep_gemm" / "alias_probe.cuh");
        ASSERT_TRUE(f.good());
        f << "#pragma once\n__device__ inline int alias_probe_val() { return 7; }\n";
    }
    {
        std::ofstream f(shortPkg / "include" / "trtllm_gen_kernels" / "fmha" / "KernelParams.h");
        ASSERT_TRUE(f.good());
        f << "// kp\n";
    }
    {
        std::ofstream f(shortPkg / "include" / "trtllm_gen_kernels" / "fmha" / "KernelParamsDecl.h");
        ASSERT_TRUE(f.good());
        f << "ALIAS_SHORT_FMHA_OK\n";
    }

    auto const deepRoot = tempDir() / "deep_alias_short_root";
    fs::create_directories(deepRoot);
    ScopedCurrentPath restoreCwd(deepRoot);

    std::string const seg(200U, 'z');
    constexpr int kDepth = 23;
    int createdDepth = 0;
    bool createdAlias = false;
    auto cleanup = [&]()
    {
        if (chdir(deepRoot.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (createdAlias && descended == createdDepth)
        {
            (void) unlink("tensorrt_llm");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }
    ASSERT_EQ(symlink(fs::canonical(shortPkg).c_str(), "tensorrt_llm"), 0);
    createdAlias = true;

    std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
    ASSERT_NE(cwdPtr, nullptr);
    fs::path const deepBase(cwdPtr.get());
    ASSERT_GT(deepBase.string().size(), static_cast<std::size_t>(PATH_MAX));
    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    auto const pkg = findPackageLocationFromModulePath(deepBase / "tensorrt_llm" / "libs" / "libtensorrt_llm.so");
    ASSERT_TRUE(pkg.found()) << pkg.detail;

    auto const dg = resolveDeepGemmIncludeDirs(pkg, /*useNvcc=*/false);
    ASSERT_TRUE(dg.found()) << dg.errorDetail;
    EXPECT_LT(dg.includeDirs[0].string().size(), static_cast<std::size_t>(PATH_MAX));
    EXPECT_TRUE(std::ifstream(dg.includeDirs[0] / "deep_gemm" / "alias_probe.cuh").good());

    auto const fmha = resolveFmhaExecPath(pkg, "", "");
    ASSERT_TRUE(fmha.found()) << fmha.errorDetail;
    fs::path const fmhaDir = fs::path(fmha.execPath).parent_path();
    EXPECT_LT(fmhaDir.string().size(), static_cast<std::size_t>(PATH_MAX));
    std::ifstream fmhaIn(fmhaDir / "KernelParamsDecl.h");
    std::string line;
    ASSERT_TRUE(static_cast<bool>(std::getline(fmhaIn, line)));
    EXPECT_EQ(line, "ALIAS_SHORT_FMHA_OK");
}

TEST_F(PackageLocationTest, DeepRelativeLoadFromLibsDirWithExternalSymlinkUnderSearchOnlyAncestor)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_0111_libs";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    auto const externalLib = tempDir() / "external_libs_target.so";
    fs::copy_file(probeSource, externalLib, fs::copy_options::overwrite_existing);

    auto const root = tempDir() / "deep_0111_libs_root";
    auto const lockedAncestor = root / "locked_0111";
    fs::create_directories(lockedAncestor);

    ScopedCurrentPath restoreCwd(lockedAncestor);

    std::string const seg(200U, 'y');
    constexpr int kDepth = 23;
    int createdDepth = 0;
    bool createdTree = false;
    auto cleanup = [&]()
    {
        (void) chmod(lockedAncestor.c_str(), 0755);
        if (chdir(lockedAncestor.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (createdTree && descended == createdDepth)
        {
            (void) unlink("tensorrt_llm/libs/libdot_probe.so");
            (void) unlink("tensorrt_llm/include/deep_gemm/probe.cuh");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
            (void) rmdir("tensorrt_llm/libs");
            (void) rmdir("tensorrt_llm/include/deep_gemm");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels/fmha");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels");
            (void) rmdir("tensorrt_llm/include");
            (void) rmdir("tensorrt_llm");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }
    ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/deep_gemm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels/fmha", 0755), 0);
    ASSERT_EQ(symlink(externalLib.c_str(), "tensorrt_llm/libs/libdot_probe.so"), 0);
    {
        std::ofstream f("tensorrt_llm/include/deep_gemm/probe.cuh");
        ASSERT_TRUE(f.good());
        f << "DOT_LIBS_DG_OK\n";
    }
    {
        std::ofstream f("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
        ASSERT_TRUE(f.good());
        f << "// kp\n";
    }
    {
        std::ofstream f("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
        ASSERT_TRUE(f.good());
        f << "DOT_LIBS_FMHA_OK\n";
    }
    createdTree = true;

    // Enter tensorrt_llm/libs and lock the ancestor to mode 0111 so getcwd() returns EACCES.
    ASSERT_EQ(chdir("tensorrt_llm/libs"), 0);
    ASSERT_EQ(chmod(lockedAncestor.c_str(), 0111), 0);
    if (geteuid() != 0)
    {
        std::unique_ptr<char, decltype(&std::free)> cwdCheck(getcwd(nullptr, 0), &std::free);
        EXPECT_EQ(cwdCheck, nullptr);
    }

    ScopedDlHandle handle(dlopen("./libdot_probe.so", RTLD_NOW | RTLD_LOCAL));
    ASSERT_NE(handle.get(), nullptr) << dlerror();
    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    auto resolvePkgFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeResolvePackageLocation"));
    auto resolveDgFn = reinterpret_cast<ResolveDeepGemmFn>(dlsym(handle.get(), "probeResolveDeepGemmIncludeDirs"));
    auto fmhaExecFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle.get(), "probeGetFmhaExecPath"));
    ASSERT_NE(resolvePkgFn, nullptr);
    ASSERT_NE(resolveDgFn, nullptr);
    ASSERT_NE(fmhaExecFn, nullptr);

    std::vector<char> pkgBuf(8192U, '\0');
    EXPECT_EQ(resolvePkgFn(pkgBuf.data(), pkgBuf.size()), 1) << pkgBuf.data();

    std::vector<char> dgBuf(8192U, '\0');
    ASSERT_EQ(resolveDgFn(/*useNvcc=*/0, dgBuf.data(), dgBuf.size()), 1) << dgBuf.data();
    {
        std::istringstream stream(dgBuf.data());
        std::string firstDir;
        ASSERT_TRUE(static_cast<bool>(std::getline(stream, firstDir)));
        std::ifstream in(fs::path(firstDir) / "deep_gemm" / "probe.cuh");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "DOT_LIBS_DG_OK");
    }

    std::vector<char> fmhaBuf(8192U, '\0');
    ASSERT_EQ(fmhaExecFn("", "", fmhaBuf.data(), fmhaBuf.size()), 1) << fmhaBuf.data();
    {
        fs::path const fmhaDir = fs::path(fmhaBuf.data()).parent_path();
        std::ifstream in(fmhaDir / "KernelParamsDecl.h");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "DOT_LIBS_FMHA_OK");
    }
}

TEST_F(PackageLocationTest, ClosedStdoutDoesNotCollideWithInheritedDirFd)
{
    auto const root = tempDir() / "closed_stdout_root";
    fs::create_directories(root);
    ScopedCurrentPath restoreCwd(root);

    std::string const seg(200U, 'c');
    constexpr int kDepth = 23;
    int createdDepth = 0;
    bool createdTree = false;
    auto cleanup = [&]()
    {
        if (chdir(root.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (createdTree && descended == createdDepth)
        {
            (void) unlink("tensorrt_llm/libs/libtensorrt_llm.so");
            (void) unlink("tensorrt_llm/include/deep_gemm/probe.cuh");
            (void) rmdir("tensorrt_llm/libs");
            (void) rmdir("tensorrt_llm/include/deep_gemm");
            (void) rmdir("tensorrt_llm/include");
            (void) rmdir("tensorrt_llm");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }
    ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/deep_gemm", 0755), 0);
    {
        std::ofstream f("tensorrt_llm/libs/libtensorrt_llm.so");
        ASSERT_TRUE(f.good());
    }
    {
        std::ofstream f("tensorrt_llm/include/deep_gemm/probe.cuh");
        ASSERT_TRUE(f.good());
        f << "CLOSED_STDOUT_OK\n";
    }
    createdTree = true;

    std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
    ASSERT_NE(cwdPtr, nullptr);
    fs::path const libPath = fs::path(cwdPtr.get()) / "tensorrt_llm" / "libs" / "libtensorrt_llm.so";
    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    pid_t const child = fork();
    ASSERT_GE(child, 0);
    if (child == 0)
    {
        // Close stdout so openat() would acquire fd 1 unless relocated above STDERR_FILENO.
        (void) close(STDOUT_FILENO);
        auto const pkg = findPackageLocationFromModulePath(libPath);
        if (!pkg.found())
        {
            _exit(30);
        }
        auto const nvccDirs = resolveDeepGemmIncludeDirs(pkg, /*useNvcc=*/true);
        if (!nvccDirs.found() || nvccDirs.inheritedDirFds.empty())
        {
            _exit(31);
        }
        for (int const fd : nvccDirs.inheritedDirFds)
        {
            if (fd <= STDERR_FILENO)
            {
                _exit(32);
            }
        }
        std::string const headerPath = (nvccDirs.includeDirs[0] / "deep_gemm" / "probe.cuh").string();
        std::string out;
        int const rc = runCommandWithInheritedFds({"/bin/cat", headerPath}, nvccDirs.inheritedDirFds, &out);
        if (rc != 0 || out != "CLOSED_STDOUT_OK\n")
        {
            _exit(33);
        }
        _exit(0);
    }

    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST_F(PackageLocationTest, DeepRelativeLoadUnderSearchOnlyAncestorPrefersWheelOverCheckoutBuild)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_0111_wheel_prec";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    // Real wheel with valid DeepGEMM and FMHA headers.
    auto const wheelPkg = tempDir() / "wheel_site" / "tensorrt_llm";
    fs::create_directories(wheelPkg / "libs");
    fs::create_directories(wheelPkg / "include" / "deep_gemm");
    fs::create_directories(wheelPkg / "include" / "trtllm_gen_kernels" / "fmha");
    auto const wheelLib = wheelPkg / "libs" / "libwheel_prec_probe.so";
    fs::copy_file(probeSource, wheelLib, fs::copy_options::overwrite_existing);
    {
        std::ofstream f(wheelPkg / "include" / "deep_gemm" / "probe.cuh");
        ASSERT_TRUE(f.good());
        f << "WHEEL_DG_OK\n";
    }
    {
        std::ofstream f(wheelPkg / "include" / "trtllm_gen_kernels" / "fmha" / "KernelParams.h");
        ASSERT_TRUE(f.good());
        f << "// kp\n";
    }
    {
        std::ofstream f(wheelPkg / "include" / "trtllm_gen_kernels" / "fmha" / "KernelParamsDecl.h");
        ASSERT_TRUE(f.good());
        f << "WHEEL_FMHA_OK\n";
    }

    auto const root = tempDir() / "deep_0111_wheel_prec_root";
    auto const lockedAncestor = root / "locked_0111";
    fs::create_directories(lockedAncestor);

    ScopedCurrentPath restoreCwd(lockedAncestor);

    std::string const seg(200U, 'p');
    constexpr int kDepth = 23;
    int createdDepth = 0;
    bool createdTree = false;
    auto cleanup = [&]()
    {
        (void) chmod(lockedAncestor.c_str(), 0755);
        if (chdir(lockedAncestor.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (createdTree && descended == createdDepth)
        {
            (void) unlink("checkout/cpp/build/libs/libprec_probe.so");
            (void) rmdir("checkout/cpp/build/libs");
            (void) rmdir("checkout/cpp/build");
            (void) rmdir("checkout/cpp");
            (void) rmdir("checkout/tensorrt_llm/include");
            (void) rmdir("checkout/tensorrt_llm");
            (void) rmdir("checkout");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }
    // Incomplete checkout containing cpp/build + tensorrt_llm/include (missing deep_gemm & fmha).
    ASSERT_EQ(mkdir("checkout", 0755), 0);
    ASSERT_EQ(mkdir("checkout/cpp", 0755), 0);
    ASSERT_EQ(mkdir("checkout/cpp/build", 0755), 0);
    ASSERT_EQ(mkdir("checkout/cpp/build/libs", 0755), 0);
    ASSERT_EQ(mkdir("checkout/tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("checkout/tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(symlink(wheelLib.c_str(), "checkout/cpp/build/libs/libprec_probe.so"), 0);
    createdTree = true;

    ASSERT_EQ(chmod(lockedAncestor.c_str(), 0111), 0);
    ScopedDlHandle handle(dlopen("checkout/cpp/build/libs/libprec_probe.so", RTLD_NOW | RTLD_LOCAL));
    ASSERT_NE(handle.get(), nullptr) << dlerror();
    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    auto resolveDgFn = reinterpret_cast<ResolveDeepGemmFn>(dlsym(handle.get(), "probeResolveDeepGemmIncludeDirs"));
    auto fmhaExecFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle.get(), "probeGetFmhaExecPath"));
    ASSERT_NE(resolveDgFn, nullptr);
    ASSERT_NE(fmhaExecFn, nullptr);

    std::vector<char> dgBuf(8192U, '\0');
    ASSERT_EQ(resolveDgFn(/*useNvcc=*/0, dgBuf.data(), dgBuf.size()), 1) << dgBuf.data();
    {
        std::istringstream stream(dgBuf.data());
        std::string firstDir;
        ASSERT_TRUE(static_cast<bool>(std::getline(stream, firstDir)));
        std::ifstream in(fs::path(firstDir) / "deep_gemm" / "probe.cuh");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "WHEEL_DG_OK");
    }

    std::vector<char> fmhaBuf(8192U, '\0');
    ASSERT_EQ(fmhaExecFn("", "", fmhaBuf.data(), fmhaBuf.size()), 1) << fmhaBuf.data();
    {
        std::ifstream in(fs::path(fmhaBuf.data()).parent_path() / "KernelParamsDecl.h");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "WHEEL_FMHA_OK");
    }
}

TEST_F(PackageLocationTest, DeepRelativeLoadLibsSymlinkFromPackageDirUnderSearchOnlyAncestor)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_0111_libs_sym";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    auto const externalLibs = tempDir() / "external_libs_dir";
    fs::create_directories(externalLibs);
    fs::copy_file(probeSource, externalLibs / "liblibs_sym_probe.so", fs::copy_options::overwrite_existing);

    auto const root = tempDir() / "deep_0111_libs_sym_root";
    auto const lockedAncestor = root / "locked_0111";
    fs::create_directories(lockedAncestor);

    ScopedCurrentPath restoreCwd(lockedAncestor);

    std::string const seg(200U, 'v');
    constexpr int kDepth = 23;
    int createdDepth = 0;
    bool createdTree = false;
    auto cleanup = [&]()
    {
        (void) chmod(lockedAncestor.c_str(), 0755);
        if (chdir(lockedAncestor.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (createdTree && descended == createdDepth)
        {
            (void) unlink("tensorrt_llm/libs");
            (void) unlink("tensorrt_llm/include/deep_gemm/probe.cuh");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
            (void) rmdir("tensorrt_llm/include/deep_gemm");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels/fmha");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels");
            (void) rmdir("tensorrt_llm/include");
            (void) rmdir("tensorrt_llm");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }
    ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/deep_gemm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels/fmha", 0755), 0);
    ASSERT_EQ(symlink(externalLibs.c_str(), "tensorrt_llm/libs"), 0);
    {
        std::ofstream f("tensorrt_llm/include/deep_gemm/probe.cuh");
        ASSERT_TRUE(f.good());
        f << "LIBS_SYM_DG_OK\n";
    }
    {
        std::ofstream f("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
        ASSERT_TRUE(f.good());
        f << "// kp\n";
    }
    {
        std::ofstream f("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
        ASSERT_TRUE(f.good());
        f << "LIBS_SYM_FMHA_OK\n";
    }
    createdTree = true;

    // Enter tensorrt_llm itself and load libs/liblibs_sym_probe.so with getcwd() denied.
    ASSERT_EQ(chdir("tensorrt_llm"), 0);
    ASSERT_EQ(chmod(lockedAncestor.c_str(), 0111), 0);
    ScopedDlHandle handle(dlopen("libs/liblibs_sym_probe.so", RTLD_NOW | RTLD_LOCAL));
    ASSERT_NE(handle.get(), nullptr) << dlerror();
    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    auto resolveDgFn = reinterpret_cast<ResolveDeepGemmFn>(dlsym(handle.get(), "probeResolveDeepGemmIncludeDirs"));
    auto fmhaExecFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle.get(), "probeGetFmhaExecPath"));
    ASSERT_NE(resolveDgFn, nullptr);
    ASSERT_NE(fmhaExecFn, nullptr);

    std::vector<char> dgBuf(8192U, '\0');
    ASSERT_EQ(resolveDgFn(/*useNvcc=*/0, dgBuf.data(), dgBuf.size()), 1) << dgBuf.data();
    {
        std::istringstream stream(dgBuf.data());
        std::string firstDir;
        ASSERT_TRUE(static_cast<bool>(std::getline(stream, firstDir)));
        std::ifstream in(fs::path(firstDir) / "deep_gemm" / "probe.cuh");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "LIBS_SYM_DG_OK");
    }

    std::vector<char> fmhaBuf(8192U, '\0');
    ASSERT_EQ(fmhaExecFn("", "", fmhaBuf.data(), fmhaBuf.size()), 1) << fmhaBuf.data();
    {
        std::ifstream in(fs::path(fmhaBuf.data()).parent_path() / "KernelParamsDecl.h");
        std::string line;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, line)));
        EXPECT_EQ(line, "LIBS_SYM_FMHA_OK");
    }
}

TEST_F(PackageLocationTest, ClosedStdoutDuringDlopenUnderSearchOnlyAncestorSurvivesStdoutRestore)
{
    auto const probeSource = getProbeLibPath();
    ASSERT_TRUE(fs::exists(probeSource)) << "Missing probe library: " << probeSource;

    auto const fakeBin = tempDir() / "fake_bin_0111_closed_out";
    writeExecutableScript(fakeBin / "pip", "#!/bin/sh\nexit 1\n");
    ScopedEnvVar pathGuard("PATH", fakeBin.string());

    auto const realLib = tempDir() / "libclosed_out_real.so";
    fs::copy_file(probeSource, realLib, fs::copy_options::overwrite_existing);

    auto const root = tempDir() / "deep_0111_closed_out_root";
    auto const lockedAncestor = root / "locked_0111";
    fs::create_directories(lockedAncestor);

    ScopedCurrentPath restoreCwd(lockedAncestor);

    std::string const seg(200U, 'o');
    constexpr int kDepth = 23;
    int createdDepth = 0;
    bool createdTree = false;
    auto cleanup = [&]()
    {
        (void) chmod(lockedAncestor.c_str(), 0755);
        if (chdir(lockedAncestor.c_str()) != 0)
        {
            return;
        }
        int descended = 0;
        for (; descended < createdDepth; ++descended)
        {
            if (chdir(seg.c_str()) != 0)
            {
                break;
            }
        }
        if (createdTree && descended == createdDepth)
        {
            (void) unlink("tensorrt_llm/libs/libclosed_out_probe.so");
            (void) unlink("tensorrt_llm/include/deep_gemm/probe.cuh");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
            (void) unlink("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
            (void) rmdir("tensorrt_llm/libs");
            (void) rmdir("tensorrt_llm/include/deep_gemm");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels/fmha");
            (void) rmdir("tensorrt_llm/include/trtllm_gen_kernels");
            (void) rmdir("tensorrt_llm/include");
            (void) rmdir("tensorrt_llm");
        }
        for (int idx = descended; idx > 0; --idx)
        {
            if (chdir("..") != 0)
            {
                break;
            }
            (void) rmdir(seg.c_str());
        }
    };

    struct CleanupGuard
    {
        decltype(cleanup)& fn;

        ~CleanupGuard()
        {
            fn();
        }
    } guard{cleanup};

    for (int idx = 0; idx < kDepth; ++idx)
    {
        ASSERT_EQ(mkdir(seg.c_str(), 0755), 0);
        ASSERT_EQ(chdir(seg.c_str()), 0);
        ++createdDepth;
    }
    ASSERT_EQ(mkdir("tensorrt_llm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/libs", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/deep_gemm", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels", 0755), 0);
    ASSERT_EQ(mkdir("tensorrt_llm/include/trtllm_gen_kernels/fmha", 0755), 0);
    ASSERT_EQ(symlink(realLib.c_str(), "tensorrt_llm/libs/libclosed_out_probe.so"), 0);
    {
        std::ofstream f("tensorrt_llm/include/deep_gemm/probe.cuh");
        ASSERT_TRUE(f.good());
        f << "CLOSED_OUT_DG_OK\n";
    }
    {
        std::ofstream f("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParams.h");
        ASSERT_TRUE(f.good());
        f << "// kp\n";
    }
    {
        std::ofstream f("tensorrt_llm/include/trtllm_gen_kernels/fmha/KernelParamsDecl.h");
        ASSERT_TRUE(f.good());
        f << "CLOSED_OUT_FMHA_OK\n";
    }
    createdTree = true;

    ASSERT_EQ(chmod(lockedAncestor.c_str(), 0111), 0);

    pid_t const child = fork();
    ASSERT_GE(child, 0);
    if (child == 0)
    {
        int const savedOut = dup(STDOUT_FILENO);
        if (savedOut < 0)
        {
            _exit(40);
        }
        (void) close(STDOUT_FILENO);
        void* handle = dlopen("tensorrt_llm/libs/libclosed_out_probe.so", RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr)
        {
            _exit(41);
        }
        if (chdir(tempDir().c_str()) != 0)
        {
            _exit(42);
        }
        // Restoring stdout must not overwrite the saved load-time directory descriptor.
        if (dup2(savedOut, STDOUT_FILENO) < 0)
        {
            _exit(43);
        }
        (void) close(savedOut);

        auto resolvePkgFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle, "probeResolvePackageLocation"));
        auto resolveDgFn = reinterpret_cast<ResolveDeepGemmFn>(dlsym(handle, "probeResolveDeepGemmIncludeDirs"));
        auto fmhaExecFn = reinterpret_cast<GetFmhaExecFn>(dlsym(handle, "probeGetFmhaExecPath"));
        if (resolvePkgFn == nullptr || resolveDgFn == nullptr || fmhaExecFn == nullptr)
        {
            _exit(44);
        }
        std::vector<char> pkgBuf(8192U, '\0');
        if (resolvePkgFn(pkgBuf.data(), pkgBuf.size()) != 1)
        {
            _exit(45);
        }
        std::vector<char> dgBuf(8192U, '\0');
        if (resolveDgFn(/*useNvcc=*/0, dgBuf.data(), dgBuf.size()) != 1)
        {
            _exit(46);
        }
        std::istringstream stream(dgBuf.data());
        std::string firstDir;
        if (!std::getline(stream, firstDir))
        {
            _exit(47);
        }
        std::ifstream dgIn(fs::path(firstDir) / "deep_gemm" / "probe.cuh");
        std::string dgLine;
        if (!std::getline(dgIn, dgLine) || dgLine != "CLOSED_OUT_DG_OK")
        {
            _exit(48);
        }
        std::vector<char> fmhaBuf(8192U, '\0');
        if (fmhaExecFn("", "", fmhaBuf.data(), fmhaBuf.size()) != 1)
        {
            _exit(49);
        }
        std::ifstream fmhaIn(fs::path(fmhaBuf.data()).parent_path() / "KernelParamsDecl.h");
        std::string fmhaLine;
        if (!std::getline(fmhaIn, fmhaLine) || fmhaLine != "CLOSED_OUT_FMHA_OK")
        {
            _exit(50);
        }
        _exit(0);
    }

    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST_F(PackageLocationTest, RunCommandWithInheritedFdsSupportsNoShebangWrapperAndPathFallthrough)
{
    // 1. Executable shell wrapper without a #! shebang succeeds both by direct path and via PATH,
    // preserving spaces and shell metacharacters like '&' without shell splitting.
    auto const wrapperDir = tempDir() / "wrapper_bin";
    fs::create_directories(wrapperDir);
    auto const noShebang = wrapperDir / "no_shebang_cc";
    {
        std::ofstream f(noShebang);
        ASSERT_TRUE(f.good());
        f << "printf 'STDOUT:%s\n' \"$1\"\n";
        f << "printf 'STDERR:%s\n' \"$2\" >&2\n";
    }
    ASSERT_EQ(chmod(noShebang.c_str(), 0755), 0);

    std::string directOut;
    int const directRc
        = runCommandWithInheritedFds({noShebang.string(), "dir with spaces/R&D", "arg two"}, {}, &directOut);
    EXPECT_EQ(directRc, 0) << directOut;
    EXPECT_NE(directOut.find("STDOUT:dir with spaces/R&D"), std::string::npos) << directOut;
    EXPECT_NE(directOut.find("STDERR:arg two"), std::string::npos) << directOut;

    // 2. PATH search continues past an earlier executable entry whose #! interpreter is missing
    // and executes a working later PATH entry.
    auto const badBinDir = tempDir() / "bad_path_bin";
    fs::create_directories(badBinDir);
    auto const badInterp = badBinDir / "no_shebang_cc";
    {
        std::ofstream f(badInterp);
        ASSERT_TRUE(f.good());
        f << "#!/nonexistent/trtllm_missing_interp_99999\n";
        f << "echo SHOULD_NOT_RUN\n";
    }
    ASSERT_EQ(chmod(badInterp.c_str(), 0755), 0);

    char const* origPath = std::getenv("PATH");
    std::string const savedPath = (origPath != nullptr) ? std::string(origPath) : std::string();
    std::string const testPath
        = badBinDir.string() + ":" + wrapperDir.string() + (savedPath.empty() ? "" : (":" + savedPath));
    ASSERT_EQ(setenv("PATH", testPath.c_str(), 1), 0);

    std::string pathOut;
    int const pathRc = runCommandWithInheritedFds({"no_shebang_cc", "R&D path", "fallback_ok"}, {}, &pathOut);
    if (origPath != nullptr)
    {
        (void) setenv("PATH", savedPath.c_str(), 1);
    }
    else
    {
        (void) unsetenv("PATH");
    }

    EXPECT_EQ(pathRc, 0) << pathOut;
    EXPECT_NE(pathOut.find("STDOUT:R&D path"), std::string::npos) << pathOut;
    EXPECT_NE(pathOut.find("STDERR:fallback_ok"), std::string::npos) << pathOut;
}

TEST_F(PackageLocationTest, RunCommandWithInheritedFdsReportsLaunchFailureWithExecutableAndOsError)
{
    // 1. Missing executable on PATH reports the executable name and OS error.
    std::string missingOut;
    int const missingRc = runCommandWithInheritedFds({"trtllm_nonexistent_compiler_xyz_99999"}, {}, &missingOut);
    EXPECT_EQ(missingRc, 127);
    EXPECT_NE(missingOut.find("trtllm_nonexistent_compiler_xyz_99999"), std::string::npos) << missingOut;
    EXPECT_NE(missingOut.find(std::strerror(ENOENT)), std::string::npos) << missingOut;

    // 2. Direct path with a missing #! interpreter reports the executable path and ENOENT.
    auto const badInterp = tempDir() / "broken_interp_cc";
    {
        std::ofstream f(badInterp);
        ASSERT_TRUE(f.good());
        f << "#!/nonexistent/trtllm_missing_interp_99999\n";
    }
    ASSERT_EQ(chmod(badInterp.c_str(), 0755), 0);

    std::string interpOut;
    int const interpRc = runCommandWithInheritedFds({badInterp.string()}, {}, &interpOut);
    EXPECT_EQ(interpRc, 127);
    EXPECT_NE(interpOut.find(badInterp.string()), std::string::npos) << interpOut;
    EXPECT_NE(interpOut.find(std::strerror(ENOENT)), std::string::npos) << interpOut;

    // 3. Direct path without execute permission reports the executable path and EACCES.
    auto const nonExec = tempDir() / "non_exec_cc";
    {
        std::ofstream f(nonExec);
        ASSERT_TRUE(f.good());
        f << "#!/bin/sh\necho NOPE\n";
    }
    ASSERT_EQ(chmod(nonExec.c_str(), 0644), 0);

    std::string permOut;
    int const permRc = runCommandWithInheritedFds({nonExec.string()}, {}, &permOut);
    EXPECT_EQ(permRc, 126);
    EXPECT_NE(permOut.find(nonExec.string()), std::string::npos) << permOut;
    EXPECT_NE(permOut.find(std::strerror(EACCES)), std::string::npos) << permOut;
}

TEST_F(PackageLocationTest, RunCommandWithInheritedFdsStopsOnHardExecErrorInsteadOfFallingThroughPath)
{
    auto const firstBin = tempDir() / "first_toolkit_bin";
    auto const secondBin = tempDir() / "second_toolkit_bin";
    fs::create_directories(firstBin);
    fs::create_directories(secondBin);

    auto const firstTool = firstBin / "preferred_nvcc";
    {
        std::ofstream f(firstTool);
        ASSERT_TRUE(f.good());
        f << "#!/bin/sh\necho FIRST_TOOLKIT\n";
    }
    ASSERT_EQ(chmod(firstTool.c_str(), 0755), 0);

    auto const secondTool = secondBin / "preferred_nvcc";
    {
        std::ofstream f(secondTool);
        ASSERT_TRUE(f.good());
        f << "#!/bin/sh\necho SECOND_TOOLKIT\n";
    }
    ASSERT_EQ(chmod(secondTool.c_str(), 0755), 0);

    char const* origPath = std::getenv("PATH");
    std::string const savedPath = (origPath != nullptr) ? std::string(origPath) : std::string();
    std::string const testPath
        = firstBin.string() + ":" + secondBin.string() + (savedPath.empty() ? "" : (":" + savedPath));
    ASSERT_EQ(setenv("PATH", testPath.c_str(), 1), 0);

    // Hold the preferred executable open for writing so execve() fails with ETXTBSY.
    // The launcher must stop and report ETXTBSY instead of silently running SECOND_TOOLKIT.
    int const busyFd = open(firstTool.c_str(), O_WRONLY | O_APPEND);
    ASSERT_GE(busyFd, 0);

    std::string busyOut;
    int const busyRc = runCommandWithInheritedFds({"preferred_nvcc"}, {}, &busyOut);
    (void) close(busyFd);

    std::string okOut;
    int const okRc = runCommandWithInheritedFds({"preferred_nvcc"}, {}, &okOut);

    if (origPath != nullptr)
    {
        (void) setenv("PATH", savedPath.c_str(), 1);
    }
    else
    {
        (void) unsetenv("PATH");
    }

    EXPECT_EQ(busyRc, 126) << busyOut;
    EXPECT_EQ(busyOut.find("SECOND_TOOLKIT"), std::string::npos) << busyOut;
    EXPECT_NE(busyOut.find(firstTool.string()), std::string::npos) << busyOut;
    EXPECT_NE(busyOut.find(std::strerror(ETXTBSY)), std::string::npos) << busyOut;

    EXPECT_EQ(okRc, 0) << okOut;
    EXPECT_EQ(okOut, "FIRST_TOOLKIT\n");

    // An interpreter symlink loop (ELOOP) must also stop and report ELOOP instead of falling through PATH.
    auto const loopA = tempDir() / "interp_loop_a";
    auto const loopB = tempDir() / "interp_loop_b";
    fs::create_symlink(loopB, loopA);
    fs::create_symlink(loopA, loopB);
    auto const loopTool = firstBin / "loop_nvcc";
    {
        std::ofstream f(loopTool);
        ASSERT_TRUE(f.good());
        f << "#!" << loopA.string() << "\n";
        f << "echo SHOULD_NOT_RUN\n";
    }
    ASSERT_EQ(chmod(loopTool.c_str(), 0755), 0);
    auto const secondLoopTool = secondBin / "loop_nvcc";
    {
        std::ofstream f(secondLoopTool);
        ASSERT_TRUE(f.good());
        f << "#!/bin/sh\necho SECOND_TOOLKIT\n";
    }
    ASSERT_EQ(chmod(secondLoopTool.c_str(), 0755), 0);

    ASSERT_EQ(setenv("PATH", testPath.c_str(), 1), 0);
    std::string loopOut;
    int const loopRc = runCommandWithInheritedFds({"loop_nvcc"}, {}, &loopOut);
    if (origPath != nullptr)
    {
        (void) setenv("PATH", savedPath.c_str(), 1);
    }
    else
    {
        (void) unsetenv("PATH");
    }

    EXPECT_EQ(loopRc, 126) << loopOut;
    EXPECT_EQ(loopOut.find("SECOND_TOOLKIT"), std::string::npos) << loopOut;
    EXPECT_NE(loopOut.find(loopTool.string()), std::string::npos) << loopOut;
    EXPECT_NE(loopOut.find(std::strerror(ELOOP)), std::string::npos) << loopOut;

    // A symlink loop in the compiler pathname itself must also stop PATH search and report ELOOP.
    auto const selfLoopA = firstBin / "self_loop_nvcc";
    auto const selfLoopB = firstBin / "self_loop_nvcc_b";
    fs::create_symlink(selfLoopB, selfLoopA);
    fs::create_symlink(selfLoopA, selfLoopB);
    auto const secondSelfLoop = secondBin / "self_loop_nvcc";
    {
        std::ofstream f(secondSelfLoop);
        ASSERT_TRUE(f.good());
        f << "#!/bin/sh\necho SECOND_TOOLKIT\n";
    }
    ASSERT_EQ(chmod(secondSelfLoop.c_str(), 0755), 0);

    ASSERT_EQ(setenv("PATH", testPath.c_str(), 1), 0);
    std::string selfLoopOut;
    int const selfLoopRc = runCommandWithInheritedFds({"self_loop_nvcc"}, {}, &selfLoopOut);

    // A non-executable earlier PATH entry (EACCES) followed by a missing-interpreter entry (ENOENT)
    // must report EACCES on the first entry (matching glibc execvp() error precedence).
    auto const noExecFirst = firstBin / "eacces_then_enoent_nvcc";
    {
        std::ofstream f(noExecFirst);
        ASSERT_TRUE(f.good());
        f << "#!/bin/sh\necho NOPE\n";
    }
    ASSERT_EQ(chmod(noExecFirst.c_str(), 0644), 0);
    auto const missingInterpSecond = secondBin / "eacces_then_enoent_nvcc";
    {
        std::ofstream f(missingInterpSecond);
        ASSERT_TRUE(f.good());
        f << "#!/nonexistent/trtllm_missing_interp_99999\necho NOPE\n";
    }
    ASSERT_EQ(chmod(missingInterpSecond.c_str(), 0755), 0);

    std::string eaccesOut;
    int const eaccesRc = runCommandWithInheritedFds({"eacces_then_enoent_nvcc"}, {}, &eaccesOut);

    if (origPath != nullptr)
    {
        (void) setenv("PATH", savedPath.c_str(), 1);
    }
    else
    {
        (void) unsetenv("PATH");
    }

    EXPECT_EQ(selfLoopRc, 126) << selfLoopOut;
    EXPECT_EQ(selfLoopOut.find("SECOND_TOOLKIT"), std::string::npos) << selfLoopOut;
    EXPECT_NE(selfLoopOut.find(selfLoopA.string()), std::string::npos) << selfLoopOut;
    EXPECT_NE(selfLoopOut.find(std::strerror(ELOOP)), std::string::npos) << selfLoopOut;

    EXPECT_EQ(eaccesRc, 126) << eaccesOut;
    EXPECT_NE(eaccesOut.find(noExecFirst.string()), std::string::npos) << eaccesOut;
    EXPECT_NE(eaccesOut.find(std::strerror(EACCES)), std::string::npos) << eaccesOut;

    // Raw PATH directories >= PATH_MAX are skipped so a valid later compiler runs, while
    // eligible raw PATH directories < PATH_MAX (including trailing separators that push the
    // joined candidate to >= PATH_MAX) reach execve() and stop with ENAMETOOLONG, as does an
    // overlong filename (> NAME_MAX) in a short PATH directory.
    auto makePathEntryOfLength = [](std::size_t len, std::size_t trailingSlashes) -> std::string
    {
        std::string entry(len, 'x');
        for (std::size_t idx = 0U; idx < len; idx += 80U)
        {
            entry[idx] = '/';
        }
        for (std::size_t idx = 0U; idx < trailingSlashes && idx < len; ++idx)
        {
            entry[len - 1U - idx] = '/';
        }
        return entry;
    };

#ifdef PATH_MAX
    constexpr std::size_t kPathMaxBytes = static_cast<std::size_t>(PATH_MAX);
#else
    constexpr std::size_t kPathMaxBytes = 4096U;
#endif
    std::string const exeName = "preferred_nvcc";
    // Calibrate the trailing-slash directory to PATH_MAX - exeName.size() - 1 (4,081 bytes for
    // preferred_nvcc on Linux) so ONLY a literal join (4,081 + '/' + 14 = 4,096 bytes) reaches
    // PATH_MAX and fails with ENAMETOOLONG, whereas a normalized join (4,095 bytes) would not.
    std::string const dir4096 = makePathEntryOfLength(kPathMaxBytes, 0U);
    std::string const dir4091 = makePathEntryOfLength(kPathMaxBytes - 5U, 0U);
    std::string const dirCalibratedSlash = makePathEntryOfLength(kPathMaxBytes - exeName.size() - 1U, 1U);

    ASSERT_EQ(setenv("PATH", (dir4096 + ":" + secondBin.string()).c_str(), 1), 0);
    std::string overlongDirOut;
    int const overlongDirRc = runCommandWithInheritedFds({exeName}, {}, &overlongDirOut);

    ASSERT_EQ(setenv("PATH", dir4096.c_str(), 1), 0);
    std::string allOverlongOut;
    int const allOverlongRc = runCommandWithInheritedFds({exeName}, {}, &allOverlongOut);

    ASSERT_EQ(setenv("PATH", (dir4091 + ":" + secondBin.string()).c_str(), 1), 0);
    std::string boundary4091Out;
    int const boundary4091Rc = runCommandWithInheritedFds({exeName}, {}, &boundary4091Out);

    ASSERT_EQ(setenv("PATH", (dirCalibratedSlash + ":" + secondBin.string()).c_str(), 1), 0);
    std::string calibratedSlashOut;
    int const calibratedSlashRc = runCommandWithInheritedFds({exeName}, {}, &calibratedSlashOut);

    std::string const shortPath = firstBin.string() + ":" + secondBin.string();
    ASSERT_EQ(setenv("PATH", shortPath.c_str(), 1), 0);
    std::string const overlongFilename(300U, 'a');
    std::string overlongNameOut;
    int const overlongNameRc = runCommandWithInheritedFds({overlongFilename}, {}, &overlongNameOut);

    if (origPath != nullptr)
    {
        (void) setenv("PATH", savedPath.c_str(), 1);
    }
    else
    {
        (void) unsetenv("PATH");
    }

    EXPECT_EQ(overlongDirRc, 0) << overlongDirOut;
    EXPECT_EQ(overlongDirOut, "SECOND_TOOLKIT\n");

    EXPECT_EQ(allOverlongRc, 127) << allOverlongOut;
    EXPECT_NE(allOverlongOut.find(exeName), std::string::npos) << allOverlongOut;
    EXPECT_NE(allOverlongOut.find(std::strerror(ENOENT)), std::string::npos) << allOverlongOut;

    EXPECT_EQ(boundary4091Rc, 126) << boundary4091Out;
    EXPECT_EQ(boundary4091Out.find("SECOND_TOOLKIT"), std::string::npos) << boundary4091Out;
    EXPECT_NE(boundary4091Out.find(std::strerror(ENAMETOOLONG)), std::string::npos) << boundary4091Out;

    EXPECT_EQ(calibratedSlashRc, 126) << calibratedSlashOut;
    EXPECT_EQ(calibratedSlashOut.find("SECOND_TOOLKIT"), std::string::npos) << calibratedSlashOut;
    EXPECT_NE(calibratedSlashOut.find(std::strerror(ENAMETOOLONG)), std::string::npos) << calibratedSlashOut;

    EXPECT_EQ(overlongNameRc, 126) << overlongNameOut;
    EXPECT_NE(overlongNameOut.find(std::strerror(ENAMETOOLONG)), std::string::npos) << overlongNameOut;
}

TEST_F(PackageLocationTest, RunCommandWithInheritedFdsPreservesSpacesMetacharactersAndStderr)
{
    auto const specialDir = tempDir() / "dir with spaces" / "R&D" / "include";
    fs::create_directories(specialDir);
    auto const headerFile = specialDir / "spaced_header.h";
    {
        std::ofstream f(headerFile);
        ASSERT_TRUE(f.good());
        f << "SPACED_AND_AMP_OK\n";
    }

    // 1. Argument boundaries with spaces and '&' are preserved (no shell splitting) and PATH resolution works.
    std::string out;
    int const okRc = runCommandWithInheritedFds({"cat", headerFile.string()}, {}, &out);
    EXPECT_EQ(okRc, 0) << out;
    EXPECT_EQ(out, "SPACED_AND_AMP_OK\n");

    // 2. Stderr is captured and non-zero exit status is returned cleanly.
    std::string errOut;
    int const failRc = runCommandWithInheritedFds({"sh", "-c", "echo COMPILER_STDERR_DIAG >&2; exit 7"}, {}, &errOut);
    EXPECT_EQ(failRc, 7);
    EXPECT_NE(errOut.find("COMPILER_STDERR_DIAG"), std::string::npos) << errOut;
}
#endif

} // namespace
