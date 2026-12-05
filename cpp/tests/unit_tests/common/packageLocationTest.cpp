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

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

#if !defined(_WIN32)
#include <climits>
#include <dlfcn.h>
#include <memory>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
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

    auto const longRoot = tempDir() / "long_origin_root";
    fs::create_directories(longRoot);
    auto const realLib = tempDir() / "liblong_origin_real.so";
    fs::copy_file(probeSource, realLib);

    std::string const segment(200U, 'd');
    constexpr int kDepth = 23; // 23 * 201 = 4623 bytes > PATH_MAX (4096)

    // Build and later tear down the >PATH_MAX directory tree step-by-step using
    // relative syscalls so no single syscall path exceeds PATH_MAX.
    int createdDepth = 0;
    bool createdLibLink = false;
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
        if (createdLibLink && descended == createdDepth)
        {
            (void) unlink("tensorrt_llm/libs/liblong_origin_probe.so");
            (void) rmdir("tensorrt_llm/libs");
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
    ASSERT_EQ(symlink(realLib.c_str(), "tensorrt_llm/libs/liblong_origin_probe.so"), 0);
    createdLibLink = true;

    std::unique_ptr<char, decltype(&std::free)> cwdPtr(getcwd(nullptr, 0), &std::free);
    ASSERT_NE(cwdPtr, nullptr);
    std::string const deepCwd(cwdPtr.get());
    ASSERT_GT(deepCwd.size(), static_cast<std::size_t>(PATH_MAX));

    ScopedDlHandle handle(dlopen("tensorrt_llm/libs/liblong_origin_probe.so", RTLD_NOW | RTLD_LOCAL));
    ASSERT_NE(handle.get(), nullptr) << dlerror();

    // Leave the deep directory before querying the loaded path.
    ASSERT_EQ(chdir(tempDir().c_str()), 0);

    auto loadedPathFn = reinterpret_cast<ResolvePkgFn>(dlsym(handle.get(), "probeGetLoadedLibraryPath"));
    ASSERT_NE(loadedPathFn, nullptr);

    std::string const expectedPath = deepCwd + "/tensorrt_llm/libs/liblong_origin_probe.so";
    std::vector<char> pathBuf(expectedPath.size() + 64U, '\0');
    int const found = loadedPathFn(pathBuf.data(), pathBuf.size());
    EXPECT_EQ(found, 1);
    EXPECT_EQ(std::string(pathBuf.data()), expectedPath);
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
#endif

} // namespace
