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

#include <gtest/gtest.h>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cuda.h>
#include <nvrtc.h>

#include "scopedSigchldIgnore.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/logger.h"

namespace tensorrt_llm::common
{
int getSMVersion()
{
    return 90;
}
} // namespace tensorrt_llm::common

#include "tensorrt_llm/deep_gemm/compiler.cuh"

namespace
{

namespace fs = std::filesystem;

constexpr char const* kInStageEnv = "TRTLLM_DG_COMPILER_TEST_IN_STAGE";
constexpr char const* kSentinelEnv = "TRTLLM_DG_COMPILER_TEST_SENTINEL";

struct FakeNvrtcState
{
    std::atomic<int> created{0};
    std::atomic<int> destroyed{0};
    std::atomic<int> outstanding{0};
    nvrtcResult nextCompileResult{NVRTC_SUCCESS};
    std::string nextCompileLog;
    std::string fakeCubin{"CUBN"};
};

FakeNvrtcState& nvrtcState()
{
    static FakeNvrtcState state;
    return state;
}

struct FakeCudaState
{
    CUresult nextLibraryLoadResult{CUDA_SUCCESS};
    std::string nextKernelName{"fp8_gemm_kernel"};
    std::atomic<int> libraryLoadCalls{0};
    std::atomic<int> libraryUnloadCalls{0};
};

FakeCudaState& cudaState()
{
    static auto* state = new FakeCudaState();
    return *state;
}

struct ScopedFakeCudaReset
{
    ~ScopedFakeCudaReset()
    {
        auto& state = cudaState();
        state.nextLibraryLoadResult = CUDA_SUCCESS;
        state.nextKernelName = "fp8_gemm_kernel";
    }
};

void setEnvVar(char const* key, std::string const& value)
{
#if defined(_WIN32)
    ASSERT_EQ(_putenv_s(key, value.c_str()), 0);
#else
    ASSERT_EQ(setenv(key, value.c_str(), 1), 0);
#endif
}

void unsetEnvVar(char const* key)
{
#if defined(_WIN32)
    (void) _putenv_s(key, "");
#else
    (void) unsetenv(key);
#endif
}

class ScopedEnvVar
{
public:
    ScopedEnvVar(char const* key, std::optional<std::string> const& value)
        : mKey(key)
    {
        char const* prev = std::getenv(key);
        if (prev != nullptr)
        {
            mPrev = std::string(prev);
        }
        if (value.has_value())
        {
            setEnvVar(key, *value);
        }
        else
        {
            unsetEnvVar(key);
        }
    }

    ~ScopedEnvVar()
    {
        if (mPrev.has_value())
        {
            setEnvVar(mKey.c_str(), *mPrev);
        }
        else
        {
            unsetEnvVar(mKey.c_str());
        }
    }

    ScopedEnvVar(ScopedEnvVar const&) = delete;
    ScopedEnvVar& operator=(ScopedEnvVar const&) = delete;

private:
    std::string mKey;
    std::optional<std::string> mPrev;
};

struct ScopedTempDir
{
    fs::path dir;

    ~ScopedTempDir()
    {
        if (!dir.empty())
        {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    }
};

FILE* openBinaryRead(fs::path const& path)
{
#if defined(_WIN32)
    return _wfopen(path.c_str(), L"rb");
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

std::size_t countDirEntries(fs::path const& dir)
{
    std::error_code ec;
    if (!fs::exists(dir, ec))
    {
        return 0U;
    }
    std::size_t count = 0U;
    for (auto it = fs::directory_iterator(dir, ec); !ec && it != fs::directory_iterator(); ++it)
    {
        ++count;
    }
    return count;
}

bool isRunningInStagedCopy()
{
    char const* val = std::getenv(kInStageEnv);
    return val != nullptr && std::string(val) == "1";
}

// Stages a copy of the running test executable under <temp>/tensorrt_llm/libs/<exe>
// alongside <temp>/tensorrt_llm/include/{deep_gemm,cuda/include} and executes the
// specified gtest filter in that child process. This keeps the CMake target in its
// standard location (working uniformly across single-config, multi-config, and
// installed cpp_test_bundle layouts), exercises the real package resolver with no
// test hooks in production code, and isolates each run from ambient checkouts and
// process-lifetime static caches across --gtest_repeat repetitions.
void runSingleTestInStagedPackage(char const* testFilter)
{
    auto const selfPath = tensorrt_llm::common::getLoadedLibraryPath();
    ASSERT_TRUE(selfPath.has_value()) << "Failed to locate running deepGemmCompilerTest binary";

    auto const uniqueSuffix = deep_gemm::jit::generateUniqueId();
    ScopedTempDir stageGuard{fs::temp_directory_path() / ("trtllm_dg_compiler_stage_" + uniqueSuffix)};
    auto const pkgDir = stageGuard.dir / "tensorrt_llm";
    auto const libsDir = pkgDir / "libs";
    auto const cacheDir = stageGuard.dir / "dg_cache";
    fs::create_directories(libsDir);
    fs::create_directories(pkgDir / "include" / "deep_gemm");
    fs::create_directories(pkgDir / "include" / "cuda" / "include");
    fs::create_directories(cacheDir);

    auto const stagedExe = libsDir / selfPath->filename();
    fs::copy_file(*selfPath, stagedExe, fs::copy_options::overwrite_existing);
#if !defined(_WIN32)
    ASSERT_EQ(chmod(stagedExe.c_str(), 0755), 0);
    auto const fakeNvccPath = stageGuard.dir / "fake_nvcc";
#else
    auto const fakeNvccPath = stageGuard.dir / "fake_nvcc.cmd";
#endif

    // Preserve the original binary directory on the loader search path so any
    // colocated shared libraries remain discoverable from the staged copy.
    auto const origBinDir = selfPath->parent_path().string();
    auto const origBundleLibDir = (selfPath->parent_path() / ".." / ".." / ".." / "lib").lexically_normal().string();
#if defined(_WIN32)
    char const* origSearch = std::getenv("PATH");
    std::string const searchVal = origBinDir + ";" + origBundleLibDir
        + ((origSearch != nullptr && origSearch[0] != '\0') ? (std::string(";") + origSearch) : "");
    ScopedEnvVar searchGuard("PATH", searchVal);
#else
    char const* origSearch = std::getenv("LD_LIBRARY_PATH");
    std::string const searchVal = origBinDir + ":" + origBundleLibDir
        + ((origSearch != nullptr && origSearch[0] != '\0') ? (std::string(":") + origSearch) : "");
    ScopedEnvVar searchGuard("LD_LIBRARY_PATH", searchVal);
#endif
    // Isolate the staged child from parent GoogleTest sharding so a parent running
    // under GTEST_TOTAL_SHARDS > 1 always executes the single filtered child test.
    auto const sentinelFile = stageGuard.dir / "child_ran.sentinel";
    ScopedEnvVar shardTotalGuard("GTEST_TOTAL_SHARDS", std::nullopt);
    ScopedEnvVar shardIndexGuard("GTEST_SHARD_INDEX", std::nullopt);
    ScopedEnvVar shardStatusGuard("GTEST_SHARD_STATUS_FILE", std::nullopt);
    ScopedEnvVar inStageGuard(kInStageEnv, std::string("1"));
    ScopedEnvVar sentinelGuard(kSentinelEnv, sentinelFile.string());
    ScopedEnvVar cacheGuard("TRTLLM_DG_CACHE_DIR", cacheDir.string());
    ScopedEnvVar nvccGuard("TRTLLM_DG_NVCC_COMPILER", fakeNvccPath.string());

    std::string const filterArg = std::string("--gtest_filter=") + testFilter;
#if !defined(_WIN32)
    std::string output;
    int const rc = tensorrt_llm::common::runCommandWithInheritedFds(
        {stagedExe.string(), filterArg, "--gtest_repeat=1", "--gtest_color=no"}, -1, &output);
    EXPECT_EQ(rc, 0) << output;
    EXPECT_TRUE(fs::exists(sentinelFile)) << "Staged child did not execute target test:\n" << output;
#else
    std::string const cmd = "\"" + stagedExe.string() + "\" " + filterArg + " --gtest_repeat=1 --gtest_color=no 2>&1";

    struct ScopedPopenPipe
    {
        FILE* stream{nullptr};

        ~ScopedPopenPipe()
        {
            if (stream != nullptr)
            {
                (void) _pclose(stream);
            }
        }

        int close() noexcept
        {
            if (stream == nullptr)
            {
                return -1;
            }
            FILE* const target = stream;
            stream = nullptr;
            return _pclose(target);
        }
    } pipeGuard{_popen(cmd.c_str(), "r")};

    ASSERT_NE(pipeGuard.stream, nullptr);
    std::string output;
    std::array<char, 256> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipeGuard.stream) != nullptr)
    {
        output += buffer.data();
    }
    int const rc = pipeGuard.close();
    EXPECT_EQ(rc, 0) << output;
    EXPECT_TRUE(fs::exists(sentinelFile)) << "Staged child did not execute target test:\n" << output;
#endif
}

void writeChildSentinelIfPassed()
{
    if (::testing::Test::HasFailure())
    {
        return;
    }
    char const* sentinelEnv = std::getenv(kSentinelEnv);
    if (sentinelEnv != nullptr && sentinelEnv[0] != '\0')
    {
        std::ofstream f(sentinelEnv);
        f << "OK\n";
    }
}

} // namespace

extern "C"
{

    char const* nvrtcGetErrorString(nvrtcResult result)
    {
        return (result == NVRTC_SUCCESS) ? "NVRTC_SUCCESS" : "NVRTC_ERROR";
    }

    nvrtcResult nvrtcCreateProgram(nvrtcProgram* prog, char const* /*src*/, char const* /*name*/, int /*numHeaders*/,
        char const* const* /*headers*/, char const* const* /*includeNames*/)
    {
        if (prog == nullptr)
        {
            return NVRTC_ERROR_INVALID_INPUT;
        }
        auto& state = nvrtcState();
        int const id = state.created.fetch_add(1) + 1;
        state.outstanding.fetch_add(1);
        *prog = reinterpret_cast<nvrtcProgram>(static_cast<uintptr_t>(id));
        return NVRTC_SUCCESS;
    }

    nvrtcResult nvrtcCompileProgram(nvrtcProgram /*prog*/, int /*numOptions*/, char const* const* /*options*/)
    {
        return nvrtcState().nextCompileResult;
    }

    nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram /*prog*/, size_t* logSizeRet)
    {
        if (logSizeRet == nullptr)
        {
            return NVRTC_ERROR_INVALID_INPUT;
        }
        *logSizeRet = nvrtcState().nextCompileLog.size() + 1U;
        return NVRTC_SUCCESS;
    }

    nvrtcResult nvrtcGetProgramLog(nvrtcProgram /*prog*/, char* log)
    {
        if (log == nullptr)
        {
            return NVRTC_ERROR_INVALID_INPUT;
        }
        auto const& text = nvrtcState().nextCompileLog;
        std::memcpy(log, text.c_str(), text.size() + 1U);
        return NVRTC_SUCCESS;
    }

    nvrtcResult nvrtcGetCUBINSize(nvrtcProgram /*prog*/, size_t* cubinSizeRet)
    {
        if (cubinSizeRet == nullptr)
        {
            return NVRTC_ERROR_INVALID_INPUT;
        }
        *cubinSizeRet = nvrtcState().fakeCubin.size();
        return NVRTC_SUCCESS;
    }

    nvrtcResult nvrtcGetCUBIN(nvrtcProgram /*prog*/, char* cubin)
    {
        if (cubin == nullptr)
        {
            return NVRTC_ERROR_INVALID_INPUT;
        }
        auto const& data = nvrtcState().fakeCubin;
        std::memcpy(cubin, data.data(), data.size());
        return NVRTC_SUCCESS;
    }

    nvrtcResult nvrtcDestroyProgram(nvrtcProgram* prog)
    {
        if (prog == nullptr || *prog == nullptr)
        {
            return NVRTC_ERROR_INVALID_PROGRAM;
        }
        auto& state = nvrtcState();
        state.destroyed.fetch_add(1);
        state.outstanding.fetch_sub(1);
        *prog = nullptr;
        return NVRTC_SUCCESS;
    }

    CUresult CUDAAPI cuGetErrorString(CUresult error, char const** pStr)
    {
        if (pStr != nullptr)
        {
            if (error == CUDA_ERROR_OUT_OF_MEMORY)
            {
                *pStr = "CUDA_ERROR_OUT_OF_MEMORY";
            }
            else if (error == CUDA_ERROR_INVALID_IMAGE)
            {
                *pStr = "CUDA_ERROR_INVALID_IMAGE";
            }
            else
            {
                *pStr = "CUDA_STUB_ERROR";
            }
        }
        return CUDA_SUCCESS;
    }

    CUresult CUDAAPI cuLibraryUnload(CUlibrary /*library*/)
    {
        cudaState().libraryUnloadCalls.fetch_add(1);
        return CUDA_SUCCESS;
    }

    CUresult CUDAAPI cuLibraryLoadData(CUlibrary* library, void const* code, CUjit_option* /*jitOptions*/,
        void** /*jitOptionsValues*/, unsigned int /*numJitOptions*/, CUlibraryOption* /*libraryOptions*/,
        void** /*libraryOptionValues*/, unsigned int /*numLibraryOptions*/)
    {
        auto& state = cudaState();
        state.libraryLoadCalls.fetch_add(1);
        if (state.nextLibraryLoadResult != CUDA_SUCCESS)
        {
            return state.nextLibraryLoadResult;
        }
        if (code == nullptr)
        {
            return CUDA_ERROR_INVALID_IMAGE;
        }
        auto const* bytes = static_cast<unsigned char const*>(code);
        if (bytes[0] != 'C' || bytes[1] != 'U' || bytes[2] != 'B' || bytes[3] != 'N')
        {
            return CUDA_ERROR_INVALID_IMAGE;
        }
        if (library != nullptr)
        {
            *library = reinterpret_cast<CUlibrary>(static_cast<uintptr_t>(1));
        }
        return CUDA_SUCCESS;
    }

    CUresult CUDAAPI cuLibraryLoadFromFile(CUlibrary* library, char const* fileName, CUjit_option* /*jitOptions*/,
        void** /*jitOptionsValues*/, unsigned int /*numJitOptions*/, CUlibraryOption* /*libraryOptions*/,
        void** /*libraryOptionValues*/, unsigned int /*numLibraryOptions*/)
    {
        auto& state = cudaState();
        state.libraryLoadCalls.fetch_add(1);
        if (state.nextLibraryLoadResult != CUDA_SUCCESS)
        {
            return state.nextLibraryLoadResult;
        }
        if (fileName == nullptr)
        {
            return CUDA_ERROR_INVALID_IMAGE;
        }
        std::ifstream in(fileName, std::ios::binary);
        std::string const content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if ((!in.good() && !in.eof()) || content.size() < 4U || content.compare(0U, 4U, "CUBN") != 0)
        {
            return CUDA_ERROR_INVALID_IMAGE;
        }
        if (library != nullptr)
        {
            *library = reinterpret_cast<CUlibrary>(static_cast<uintptr_t>(1));
        }
        return CUDA_SUCCESS;
    }

    CUresult CUDAAPI cuLibraryGetKernelCount(unsigned int* count, CUlibrary /*library*/)
    {
        if (count != nullptr)
        {
            *count = 1U;
        }
        return CUDA_SUCCESS;
    }

    CUresult CUDAAPI cuLibraryEnumerateKernels(CUkernel* kernels, unsigned int numKernels, CUlibrary /*library*/)
    {
        if (kernels != nullptr && numKernels > 0U)
        {
            kernels[0] = reinterpret_cast<CUkernel>(static_cast<uintptr_t>(1));
        }
        return CUDA_SUCCESS;
    }

    CUresult CUDAAPI cuKernelGetName(char const** name, CUkernel /*hfunc*/)
    {
        if (name != nullptr)
        {
            *name = cudaState().nextKernelName.c_str();
        }
        return CUDA_SUCCESS;
    }

} // extern "C"

namespace
{

uint32_t nextShapeN()
{
    static uint32_t sNextShapeN = 128U;
    uint32_t const shapeN = sNextShapeN;
    sNextShapeN += 128U;
    return shapeN;
}

TEST(DeepGemmCompilerTest, NvrtcBuildDestroysProgramOnDefaultSuccessFailureAndDumpCubin)
{
    if (!isRunningInStagedCopy())
    {
        runSingleTestInStagedPackage(
            "DeepGemmCompilerTest.NvrtcBuildDestroysProgramOnDefaultSuccessFailureAndDumpCubin");
        return;
    }

    auto& state = nvrtcState();
    state.created.store(0);
    state.destroyed.store(0);
    state.outstanding.store(0);
    state.nextCompileResult = NVRTC_SUCCESS;
    state.nextCompileLog.clear();

    deep_gemm::jit::kJitUseNvcc = false;
    deep_gemm::jit::kJitDumpCubin = false;
    deep_gemm::jit::kKernelName = "nvrtc_kernel.cubin";

    // Default !kJitDumpCubin success path must destroy every created nvrtcProgram.
    auto* rt1 = deep_gemm::jit::Compiler::getInstance().build(
        nextShapeN(), 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
    auto* rt2 = deep_gemm::jit::Compiler::getInstance().build(
        nextShapeN(), 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
    ASSERT_NE(rt1, nullptr);
    ASSERT_NE(rt2, nullptr);
    EXPECT_EQ(state.created.load(), 2);
    EXPECT_EQ(state.destroyed.load(), 2);
    EXPECT_EQ(state.outstanding.load(), 0);

    // Compile failure must destroy the nvrtcProgram and propagate the NVRTC log.
    state.nextCompileResult = NVRTC_ERROR_COMPILATION;
    state.nextCompileLog = "SYNTHETIC_NVRTC_COMPILE_LOG";
    try
    {
        (void) deep_gemm::jit::Compiler::getInstance().build(
            nextShapeN(), 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
        FAIL() << "Expected std::runtime_error on NVRTC compile failure";
    }
    catch (std::runtime_error const& exc)
    {
        std::string const msg(exc.what());
        EXPECT_NE(msg.find("NVRTC compilation failed"), std::string::npos) << msg;
        EXPECT_NE(msg.find("SYNTHETIC_NVRTC_COMPILE_LOG"), std::string::npos) << msg;
    }
    EXPECT_EQ(state.created.load(), 3);
    EXPECT_EQ(state.destroyed.load(), 3);
    EXPECT_EQ(state.outstanding.load(), 0);

    // kJitDumpCubin=true path must destroy the program and remove the temporary attempt dir.
    state.nextCompileResult = NVRTC_SUCCESS;
    state.nextCompileLog.clear();
    deep_gemm::jit::kJitDumpCubin = true;
    auto* rt3 = deep_gemm::jit::Compiler::getInstance().build(
        nextShapeN(), 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
    ASSERT_NE(rt3, nullptr);
    EXPECT_EQ(state.created.load(), 4);
    EXPECT_EQ(state.destroyed.load(), 4);
    EXPECT_EQ(state.outstanding.load(), 0);
    EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);
    writeChildSentinelIfPassed();
}

TEST(DeepGemmCompilerTest, NvccBuildPropagatesFailureAndCleansTemporaryDirectory)
{
    if (!isRunningInStagedCopy())
    {
        runSingleTestInStagedPackage("DeepGemmCompilerTest.NvccBuildPropagatesFailureAndCleansTemporaryDirectory");
        return;
    }

    char const* nvccEnv = std::getenv("TRTLLM_DG_NVCC_COMPILER");
    ASSERT_NE(nvccEnv, nullptr);
    fs::path const fakeNvccPath(nvccEnv);

    deep_gemm::jit::kJitUseNvcc = true;
    deep_gemm::jit::kJitDumpCubin = false;
    deep_gemm::jit::kKernelName = "nvcc_kernel.cubin";

#if defined(_WIN32)
    // Failing .cmd compiler wrapper writes partial output into tmpPath, emits stderr diagnostics, and exits nonzero.
    {
        std::ofstream f(fakeNvccPath);
        ASSERT_TRUE(f.good());
        f << "@echo off\r\n";
        f << "set \"out=\"\r\n";
        f << ":loop\r\n";
        f << "if \"%~1\"==\"\" goto done\r\n";
        f << "if \"%~1\"==\"-o\" set \"out=%~2\"\r\n";
        f << "shift\r\n";
        f << "goto loop\r\n";
        f << ":done\r\n";
        f << "if not \"%out%\"==\"\" echo PARTIAL>\"%out%\"\r\n";
        f << "echo SYNTHETIC_NVCC_STDERR_DIAG 1>&2\r\n";
        f << "exit /b 2\r\n";
    }
#else
    // Failing compiler writes partial output into tmpPath, emits stderr diagnostics, and exits nonzero.
    {
        std::ofstream f(fakeNvccPath);
        ASSERT_TRUE(f.good());
        f << "#!/bin/sh\n";
        f << "out=''\n";
        f << "while [ $# -gt 0 ]; do\n";
        f << "  if [ \"$1\" = \"-o\" ]; then shift; out=\"$1\"; fi\n";
        f << "  shift\n";
        f << "done\n";
        f << "if [ -n \"$out\" ]; then printf 'PARTIAL' > \"$out\"; fi\n";
        f << "echo 'SYNTHETIC_NVCC_STDERR_DIAG' >&2\n";
        f << "exit 2\n";
    }
    ASSERT_EQ(chmod(fakeNvccPath.c_str(), 0755), 0);
#endif

    // Two consecutive failing attempts on the same shape must propagate diagnostics and leave zero files in tmp/.
    uint32_t const failShapeN = nextShapeN();
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        try
        {
            (void) deep_gemm::jit::Compiler::getInstance().build(
                failShapeN, 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
            FAIL() << "Expected std::runtime_error on NVCC failure (attempt " << attempt << ")";
        }
        catch (std::runtime_error const& exc)
        {
            std::string const msg(exc.what());
            EXPECT_NE(msg.find("NVCC compilation failed"), std::string::npos) << msg;
            EXPECT_NE(msg.find("SYNTHETIC_NVCC_STDERR_DIAG"), std::string::npos) << msg;
        }
        EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);
    }

#if !defined(_WIN32)
    auto countCachedCubins = []() -> std::size_t
    {
        std::size_t count = 0U;
        if (fs::exists(deep_gemm::jit::getCacheDir()))
        {
            for (auto const& entry : fs::recursive_directory_iterator(deep_gemm::jit::getCacheDir()))
            {
                if (entry.path().filename() == deep_gemm::jit::kKernelName)
                {
                    ++count;
                }
            }
        }
        return count;
    };

    // Reusing the same failing compiler (writes PARTIAL and exits 2) under SIGCHLD=SIG_IGN (ECHILD)
    // must reach cuLibraryLoadFromFile, reject PARTIAL recoverably, preserve both compiler and validation diagnostics,
    // clean tmp/, and leave no cached cubin on disk.
    {
        tensorrt_llm::testing::ScopedSigchldIgnore sigGuard;
        ScopedFakeCudaReset cudaReset;
        int const loadsBefore = cudaState().libraryLoadCalls.load();

        uint32_t const partialFailShapeN = nextShapeN();
        try
        {
            (void) deep_gemm::jit::Compiler::getInstance().build(
                partialFailShapeN, 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
            FAIL() << "Expected std::runtime_error when failing nvcc writes PARTIAL under SIG_IGN";
        }
        catch (std::runtime_error const& exc)
        {
            std::string const msg(exc.what());
            EXPECT_NE(msg.find("NVCC compilation failed"), std::string::npos) << msg;
            EXPECT_NE(msg.find("SYNTHETIC_NVCC_STDERR_DIAG"), std::string::npos) << msg;
            EXPECT_NE(msg.find("cuLibraryLoadFromFile failed"), std::string::npos) << msg;
            EXPECT_NE(msg.find("CUDA_ERROR_INVALID_IMAGE"), std::string::npos) << msg;
        }
        EXPECT_EQ(cudaState().libraryLoadCalls.load(), loadsBefore + 1);
        EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);
        EXPECT_EQ(countCachedCubins(), 0U) << "Failed PARTIAL artifact must not be published to disk cache";
    }
#endif

#if defined(_WIN32)
    // A configured .cmd compiler wrapper must launch cleanly and remove tmp/.
    {
        std::ofstream f(fakeNvccPath);
        ASSERT_TRUE(f.good());
        f << "@echo off\r\n";
        f << "set \"out=\"\r\n";
        f << ":loop\r\n";
        f << "if \"%~1\"==\"\" goto done\r\n";
        f << "if \"%~1\"==\"-o\" set \"out=%~2\"\r\n";
        f << "shift\r\n";
        f << "goto loop\r\n";
        f << ":done\r\n";
        f << "echo CUBN>\"%out%\"\r\n";
        f << "exit /b 0\r\n";
    }
#else
    // An executable shell wrapper without a #! shebang emits the fake CUBN marker
    // (and optional stderr diagnostics when TRTLLM_DG_TEST_NVCC_STDERR is set).
    {
        std::ofstream f(fakeNvccPath);
        ASSERT_TRUE(f.good());
        f << "out=''\n";
        f << "while [ $# -gt 0 ]; do\n";
        f << "  if [ \"$1\" = \"-o\" ]; then shift; out=\"$1\"; fi\n";
        f << "  shift\n";
        f << "done\n";
        f << "if [ -n \"$TRTLLM_DG_TEST_NVCC_STDERR\" ]; then echo \"$TRTLLM_DG_TEST_NVCC_STDERR\" >&2; fi\n";
        f << "if [ -n \"$TRTLLM_DG_TEST_REQUIRE_ASSIGN\" ] && [ \"$CCACHE_DISABLE\" != \"1\" ]; then echo "
             "'MISSING_ASSIGN' >&2; exit 3; fi\n";
        f << "printf 'CUBN' > \"$out\"\n";
    }
    ASSERT_EQ(chmod(fakeNvccPath.c_str(), 0755), 0);
#endif

    auto* rt = deep_gemm::jit::Compiler::getInstance().build(
        nextShapeN(), 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
    ASSERT_NE(rt, nullptr);
    EXPECT_NE(rt->getKernel(), nullptr);
    EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);

#if !defined(_WIN32)
    // Reuse fakeNvccPath via wrapper-with-arguments ("/bin/sh <fakeNvcc>"), verify a bare leading assignment fails
    // with a diagnostic recommending the "env" form, and verify explicit "env CCACHE_DISABLE=1 <fakeNvcc>" succeeds.
    {
        ScopedEnvVar wrappedEnv("TRTLLM_DG_NVCC_COMPILER", "/bin/sh '" + fakeNvccPath.string() + "'");
        auto* rtWrapped = deep_gemm::jit::Compiler::getInstance().build(
            nextShapeN(), 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
        ASSERT_NE(rtWrapped, nullptr);
        EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);
    }
    {
        ScopedEnvVar unsetCcache("CCACHE_DISABLE", std::nullopt);
        ScopedEnvVar requireAssign("TRTLLM_DG_TEST_REQUIRE_ASSIGN", "1");

        {
            ScopedEnvVar bareAssignEnv("TRTLLM_DG_NVCC_COMPILER", "CCACHE_DISABLE=1 '" + fakeNvccPath.string() + "'");
            try
            {
                (void) deep_gemm::jit::Compiler::getInstance().build(
                    nextShapeN(), 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
                FAIL() << "Expected std::runtime_error for bare leading env assignment";
            }
            catch (std::runtime_error const& exc)
            {
                std::string const msg(exc.what());
                EXPECT_NE(msg.find("NVCC compilation failed"), std::string::npos) << msg;
                EXPECT_NE(msg.find("CCACHE_DISABLE=1"), std::string::npos) << msg;
                EXPECT_NE(msg.find("env CCACHE_DISABLE=1 ccache nvcc"), std::string::npos) << msg;
            }
            EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);
        }
        {
            ScopedEnvVar envWrap("TRTLLM_DG_NVCC_COMPILER", "env CCACHE_DISABLE=1 '" + fakeNvccPath.string() + "'");
            auto* rtAssign = deep_gemm::jit::Compiler::getInstance().build(
                nextShapeN(), 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
            ASSERT_NE(rtAssign, nullptr);
            EXPECT_NE(rtAssign->getKernel(), nullptr);
            EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);
        }
    }
    {
        tensorrt_llm::testing::ScopedSigchldIgnore sigGuard;
        ScopedFakeCudaReset cudaReset;

        // Driver-level cuLibraryLoadFromFile failure on a valid cubin under ECHILD must not terminate the process,
        // must preserve both compiler output and driver error, clean tmp/, and populate neither disk nor memory cache.
        {
            uint32_t const driverFailShapeN = nextShapeN();
            std::size_t const cachedBefore = countCachedCubins();
            int const loadsBefore = cudaState().libraryLoadCalls.load();
            int const unloadsBefore = cudaState().libraryUnloadCalls.load();
            cudaState().nextLibraryLoadResult = CUDA_ERROR_OUT_OF_MEMORY;
            ScopedEnvVar stderrEnv("TRTLLM_DG_TEST_NVCC_STDERR", "DRIVER_LOAD_STDERR_DIAG");
            try
            {
                (void) deep_gemm::jit::Compiler::getInstance().build(
                    driverFailShapeN, 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
                FAIL() << "Expected std::runtime_error on CUDA driver load failure under SIG_IGN";
            }
            catch (std::runtime_error const& exc)
            {
                std::string const msg(exc.what());
                EXPECT_NE(msg.find("NVCC compilation failed"), std::string::npos) << msg;
                EXPECT_NE(msg.find("DRIVER_LOAD_STDERR_DIAG"), std::string::npos) << msg;
                EXPECT_NE(msg.find("cuLibraryLoadFromFile failed"), std::string::npos) << msg;
                EXPECT_NE(msg.find("CUDA_ERROR_OUT_OF_MEMORY"), std::string::npos) << msg;
            }
            EXPECT_EQ(cudaState().libraryLoadCalls.load(), loadsBefore + 1);
            EXPECT_EQ(cudaState().libraryUnloadCalls.load(), unloadsBefore);
            EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);
            EXPECT_EQ(countCachedCubins(), cachedBefore);

            // Retrying the same shape after clearing the driver error must validate once, retain the loaded library
            // and kernel, publish to cache, and serve the first getKernel() call without a second driver load.
            cudaState().nextLibraryLoadResult = CUDA_SUCCESS;
            auto* rtRecovered = deep_gemm::jit::Compiler::getInstance().build(
                driverFailShapeN, 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
            ASSERT_NE(rtRecovered, nullptr);
            EXPECT_EQ(cudaState().libraryLoadCalls.load(), loadsBefore + 2);
            EXPECT_EQ(cudaState().libraryUnloadCalls.load(), unloadsBefore);
            EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);
            EXPECT_EQ(countCachedCubins(), cachedBefore + 1U);

            cudaState().nextLibraryLoadResult = CUDA_ERROR_OUT_OF_MEMORY;
            EXPECT_NE(rtRecovered->getKernel(), nullptr);
            EXPECT_EQ(cudaState().libraryLoadCalls.load(), loadsBefore + 2);
            cudaState().nextLibraryLoadResult = CUDA_SUCCESS;
        }

        // Kernel-name validation failure after cuLibraryLoadFromFile succeeds must unload the rejected library,
        // survive, preserve both compiler and validation diagnostics, clean tmp/, and populate neither cache.
        {
            uint32_t const missingKernelShapeN = nextShapeN();
            std::size_t const cachedBefore = countCachedCubins();
            int const loadsBefore = cudaState().libraryLoadCalls.load();
            int const unloadsBefore = cudaState().libraryUnloadCalls.load();
            cudaState().nextKernelName = "unexpected_kernel";
            ScopedEnvVar stderrEnv("TRTLLM_DG_TEST_NVCC_STDERR", "MISSING_KERNEL_STDERR_DIAG");
            try
            {
                (void) deep_gemm::jit::Compiler::getInstance().build(
                    missingKernelShapeN, 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
                FAIL() << "Expected std::runtime_error when fp8_gemm_kernel is missing under SIG_IGN";
            }
            catch (std::runtime_error const& exc)
            {
                std::string const msg(exc.what());
                EXPECT_NE(msg.find("NVCC compilation failed"), std::string::npos) << msg;
                EXPECT_NE(msg.find("MISSING_KERNEL_STDERR_DIAG"), std::string::npos) << msg;
                EXPECT_NE(msg.find("Failed to find fp8_gemm_kernel"), std::string::npos) << msg;
            }
            EXPECT_EQ(cudaState().libraryLoadCalls.load(), loadsBefore + 1);
            EXPECT_EQ(cudaState().libraryUnloadCalls.load(), unloadsBefore + 1);
            EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);
            EXPECT_EQ(countCachedCubins(), cachedBefore);

            cudaState().nextKernelName = "fp8_gemm_kernel";
            auto* rtSigIgn = deep_gemm::jit::Compiler::getInstance().build(
                missingKernelShapeN, 128, 64, 64, 128, 1, 4, 1, deep_gemm::GemmType::Normal, false);
            ASSERT_NE(rtSigIgn, nullptr);
            EXPECT_EQ(cudaState().libraryLoadCalls.load(), loadsBefore + 2);
            EXPECT_EQ(cudaState().libraryUnloadCalls.load(), unloadsBefore + 1);
            EXPECT_EQ(countDirEntries(deep_gemm::jit::getTmpDir()), 0U);
            EXPECT_EQ(countCachedCubins(), cachedBefore + 1U);

            cudaState().nextLibraryLoadResult = CUDA_ERROR_OUT_OF_MEMORY;
            EXPECT_NE(rtSigIgn->getKernel(), nullptr);
            EXPECT_EQ(cudaState().libraryLoadCalls.load(), loadsBefore + 2);
            cudaState().nextLibraryLoadResult = CUDA_SUCCESS;
        }
    }
#endif

    writeChildSentinelIfPassed();
}

TEST(DeepGemmCompilerTest, WindowsPopenLaunchFailureReportsExecutableAndOsError)
{
    std::string const fakeExe = R"(C:\CUDA\bin\nvcc.exe)";
    std::vector<std::string> const command = {fakeExe, "kernel.cu", "-o", "kernel.cubin"};

    // Null _popen with EMFILE must report executable and OS error rather than exit code -1.
    {
        int opened = 0;
        int closed = 0;
        std::string captured;
        int const rc = deep_gemm::jit::detail::runCommandWithPopen(
            command,
            [&](char const*, char const*) -> FILE*
            {
                errno = EMFILE;
                return nullptr;
            },
            [&](FILE*) -> int
            {
                ++closed;
                return 0;
            },
            &captured);
        EXPECT_EQ(rc, -1);
        EXPECT_EQ(opened, 0);
        EXPECT_EQ(closed, 0);
        std::string const message = deep_gemm::jit::detail::formatNvccFailureMessage(rc, captured);
        EXPECT_NE(message.find("NVCC compilation failed: failed to launch '" + fakeExe + "': "), std::string::npos)
            << message;
        EXPECT_NE(message.find(std::generic_category().message(EMFILE)), std::string::npos) << message;
        EXPECT_EQ(message.find("exit code -1"), std::string::npos) << message;
    }

    // Null _popen with errno == 0 must still report executable and avoid exit code -1.
    {
        int closed = 0;
        std::string captured;
        int const rc = deep_gemm::jit::detail::runCommandWithPopen(
            command,
            [](char const*, char const*) -> FILE*
            {
                errno = 0;
                return nullptr;
            },
            [&](FILE*) -> int
            {
                ++closed;
                return 0;
            },
            &captured);
        EXPECT_EQ(rc, -1);
        EXPECT_EQ(closed, 0);
        std::string const message = deep_gemm::jit::detail::formatNvccFailureMessage(rc, captured);
        EXPECT_EQ(message, "NVCC compilation failed: failed to launch '" + fakeExe + "': popen returned null");
        EXPECT_EQ(message.find("exit code -1"), std::string::npos) << message;
    }

    fs::path const tempDir = fs::temp_directory_path() / ("trtllm_dg_popen_test_" + deep_gemm::jit::generateUniqueId());
    ASSERT_TRUE(fs::create_directories(tempDir)) << "Failed to create unique test directory " << tempDir;
    ScopedTempDir tempGuard{tempDir};

    // Successful _popen with compiler stderr and nonzero _pclose status preserves diagnostic and closes pipe once.
    {
        fs::path const stderrFile = tempGuard.dir / "nvcc_stderr.txt";
        {
            std::ofstream out(stderrFile, std::ios::binary);
            ASSERT_TRUE(out.good());
            out << "nvcc fatal : bad flag\n";
            out.flush();
            ASSERT_TRUE(out.good());
        }
        FILE* const stream = openBinaryRead(stderrFile);
        ASSERT_NE(stream, nullptr) << "Failed to open test fixture stream in " << tempGuard.dir;

        int opened = 0;
        int closed = 0;
        std::string captured;
        int const rc = deep_gemm::jit::detail::runCommandWithPopen(
            command,
            [&](char const*, char const*) -> FILE*
            {
                ++opened;
                return stream;
            },
            [&](FILE* fp) -> int
            {
                ++closed;
                if (fp != nullptr)
                {
                    std::fclose(fp);
                }
                return 2;
            },
            &captured);
        EXPECT_EQ(opened, 1);
        EXPECT_EQ(closed, 1);
        EXPECT_EQ(rc, 2);
        EXPECT_EQ(deep_gemm::jit::detail::formatNvccFailureMessage(rc, captured),
            "NVCC compilation failed: nvcc fatal : bad flag");
    }

    // Successful _popen with empty output and nonzero _pclose status reports exit code cleanly.
    {
        fs::path const emptyFile = tempGuard.dir / "nvcc_empty.txt";
        {
            std::ofstream out(emptyFile, std::ios::binary);
            ASSERT_TRUE(out.good());
        }
        FILE* const stream = openBinaryRead(emptyFile);
        ASSERT_NE(stream, nullptr) << "Failed to open empty test fixture stream in " << tempGuard.dir;

        int opened = 0;
        int closed = 0;
        std::string captured;
        int const rc = deep_gemm::jit::detail::runCommandWithPopen(
            command,
            [&](char const*, char const*) -> FILE*
            {
                ++opened;
                return stream;
            },
            [&](FILE* fp) -> int
            {
                ++closed;
                if (fp != nullptr)
                {
                    std::fclose(fp);
                }
                return 3;
            },
            &captured);
        EXPECT_EQ(opened, 1);
        EXPECT_EQ(closed, 1);
        EXPECT_EQ(rc, 3);
        EXPECT_EQ(
            deep_gemm::jit::detail::formatNvccFailureMessage(rc, captured), "NVCC compilation failed (exit code 3)");
    }

    EXPECT_EQ(deep_gemm::jit::detail::formatNvccFailureMessage(-1, "   \n", true),
        "NVCC compilation failed (child exit status unavailable and no valid cubin produced)");
}

#if !defined(_WIN32)
TEST(DeepGemmCompilerTest, ParseNvccCompilerCommandExpandsVarsTildeQuotesAndRejectsCmdSub)
{
    std::vector<std::string> argv;
    std::string err;

    {
        ScopedEnvVar varGuard("TRTLLM_TEST_CUDA_DIR", "/opt/cuda 12.8");
        ASSERT_TRUE(
            deep_gemm::jit::detail::parseNvccCompilerCommand("\"$TRTLLM_TEST_CUDA_DIR/bin/nvcc\" --opt", argv, &err))
            << err;
        EXPECT_EQ(argv, (std::vector<std::string>{"/opt/cuda 12.8/bin/nvcc", "--opt"}));
    }

    fs::path const tempDir = fs::temp_directory_path() / ("trtllm_dg_parse_test_" + deep_gemm::jit::generateUniqueId());
    ASSERT_TRUE(fs::create_directories(tempDir)) << "Failed to create unique test directory " << tempDir;
    ScopedTempDir tempGuard{tempDir};

    {
        ScopedEnvVar homeGuard("HOME", tempGuard.dir.string());
        ASSERT_TRUE(deep_gemm::jit::detail::parseNvccCompilerCommand("~/bin/nvcc", argv, &err)) << err;
        EXPECT_EQ(argv, (std::vector<std::string>{(tempGuard.dir / "bin" / "nvcc").string()}));
    }

    // Existing unquoted path with spaces must stay a single executable path rather than splitting.
    fs::path const spacedDir = tempGuard.dir / "dir with spaces";
    ASSERT_TRUE(fs::create_directories(spacedDir));
    fs::path const spacedExe = spacedDir / "fake_nvcc";
    {
        std::ofstream out(spacedExe);
        ASSERT_TRUE(out.good());
        out << "#!/bin/sh\n";
    }
    ASSERT_TRUE(deep_gemm::jit::detail::parseNvccCompilerCommand(spacedExe.string(), argv, &err)) << err;
    EXPECT_EQ(argv, (std::vector<std::string>{spacedExe.string()}));

    // Command substitution and unbalanced quotes must be rejected cleanly.
    EXPECT_FALSE(deep_gemm::jit::detail::parseNvccCompilerCommand("$(echo nvcc)", argv, &err));
    EXPECT_NE(err.find("command substitution"), std::string::npos) << err;

    EXPECT_FALSE(deep_gemm::jit::detail::parseNvccCompilerCommand("\"ccache nvcc", argv, &err));
    EXPECT_FALSE(err.empty());
}
#endif

} // namespace
