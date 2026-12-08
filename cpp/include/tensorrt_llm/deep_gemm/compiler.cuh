/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <cassert>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "jit_utils.cuh"
#include "nvrtc.h"
#include "runtime.cuh"
#include "scheduler.cuh"
#include "tensorrt_llm/common/packageLocation.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <wordexp.h>
#endif

namespace deep_gemm::jit
{

namespace detail
{

template <typename PopenFn, typename PcloseFn>
inline int runCommandWithPopen(
    std::vector<std::string> const& command, PopenFn&& popenFn, PcloseFn&& pcloseFn, std::string* capturedOutput)
{
    std::string cmd;
    for (auto const& arg : command)
    {
        cmd += arg + " ";
    }
    cmd += "2>&1";

    struct ScopedPopenPipe
    {
        FILE* stream{nullptr};
        PcloseFn& closeFn;

        ~ScopedPopenPipe()
        {
            if (stream != nullptr)
            {
                (void) closeFn(stream);
            }
        }

        int close()
        {
            if (stream == nullptr)
            {
                return -1;
            }
            FILE* const target = stream;
            stream = nullptr;
            return closeFn(target);
        }
    };

    errno = 0;
    ScopedPopenPipe pipeGuard{popenFn(cmd.c_str(), "r"), pcloseFn};
    int const popenErrno = pipeGuard.stream == nullptr ? errno : 0;

    if (pipeGuard.stream == nullptr)
    {
        if (capturedOutput != nullptr)
        {
            std::string const executable = command.empty() ? std::string("<empty>") : command.front();
            *capturedOutput = "failed to launch '" + executable
                + "': " + (popenErrno != 0 ? std::generic_category().message(popenErrno) : "popen returned null");
        }
        return -1;
    }

    std::array<char, 256> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipeGuard.stream) != nullptr)
    {
        if (capturedOutput != nullptr)
        {
            *capturedOutput += buffer.data();
        }
    }
    return pipeGuard.close();
}

#if !defined(_WIN32)
inline bool parseNvccCompilerCommand(
    std::string const& raw, std::vector<std::string>& outArgv, std::string* errorDetail = nullptr)
{
    outArgv.clear();
    if (raw.empty())
    {
        if (errorDetail != nullptr)
        {
            *errorDetail = "TRTLLM_DG_NVCC_COMPILER is empty";
        }
        return false;
    }

    // Preserve an existing literal executable path verbatim (including unquoted spaces or '&').
    std::error_code ec;
    if (std::filesystem::exists(raw, ec) && !ec && !std::filesystem::is_directory(raw, ec) && !ec)
    {
        outArgv.push_back(raw);
        return true;
    }

    struct ScopedWordexp
    {
        wordexp_t data{};
        bool active{false};

        ~ScopedWordexp()
        {
            if (active)
            {
                ::wordfree(&data);
            }
        }
    } expanded;

    int const wrc = ::wordexp(raw.c_str(), &expanded.data, WRDE_NOCMD);
    if (wrc == 0 || wrc == WRDE_NOSPACE)
    {
        expanded.active = true;
    }
    if (wrc != 0)
    {
        if (errorDetail != nullptr)
        {
            char const* reason = "invalid syntax";
            if (wrc == WRDE_CMDSUB)
            {
                reason = "command substitution is not permitted";
            }
            else if (wrc == WRDE_BADCHAR)
            {
                reason = "contains unsupported shell metacharacter";
            }
            else if (wrc == WRDE_NOSPACE)
            {
                reason = "out of memory";
            }
            *errorDetail = "invalid TRTLLM_DG_NVCC_COMPILER '" + raw + "': " + reason;
        }
        return false;
    }

    if (expanded.data.we_wordc == 0U || expanded.data.we_wordv[0] == nullptr || expanded.data.we_wordv[0][0] == '\0')
    {
        if (errorDetail != nullptr)
        {
            *errorDetail = "TRTLLM_DG_NVCC_COMPILER '" + raw + "' expanded to an empty command";
        }
        return false;
    }

    outArgv.reserve(expanded.data.we_wordc);
    for (std::size_t idx = 0U; idx < expanded.data.we_wordc; ++idx)
    {
        outArgv.emplace_back(expanded.data.we_wordv[idx]);
    }
    return true;
}

inline bool looksLikeEnvAssignment(std::string_view token) noexcept
{
    std::size_t const eq = token.find('=');
    if (eq == 0U || eq == std::string_view::npos)
    {
        return false;
    }
    unsigned char const first = static_cast<unsigned char>(token[0]);
    if (std::isalpha(first) == 0 && first != '_')
    {
        return false;
    }
    for (std::size_t idx = 1U; idx < eq; ++idx)
    {
        unsigned char const ch = static_cast<unsigned char>(token[idx]);
        if (std::isalnum(ch) == 0 && ch != '_')
        {
            return false;
        }
    }
    return true;
}
#endif

inline std::string formatNvccFailureMessage(int const nvccExitCode, std::string output,
    bool const statusUnavailable = false, std::string const& validationError = {})
{
    while (!output.empty() && (output.back() == '\n' || output.back() == '\r' || output.back() == ' '))
    {
        output.pop_back();
    }
    std::string message = "NVCC compilation failed";
    if (!output.empty())
    {
        message += ": " + output;
        if (statusUnavailable && !validationError.empty())
        {
            message += " (child exit status unavailable; cubin validation failed: " + validationError + ")";
        }
    }
    else if (statusUnavailable)
    {
        if (!validationError.empty())
        {
            message += " (child exit status unavailable; cubin validation failed: " + validationError + ")";
        }
        else
        {
            message += " (child exit status unavailable and no valid cubin produced)";
        }
    }
    else
    {
        message += " (exit code " + std::to_string(nvccExitCode) + ")";
    }
    return message;
}

} // namespace detail

// Generate a unique ID for temporary directories to avoid collisions
std::string generateUniqueId()
{
    // Use current time and random number to generate a unique ID
    static std::mt19937 gen(std::random_device{}());
    static std::uniform_int_distribution<> distrib(0, 999999);

    auto now = std::chrono::system_clock::now();
    auto now_ms = std::chrono::time_point_cast<std::chrono::milliseconds>(now);
    auto value = now_ms.time_since_epoch().count();

    // Use the static random generator
    int random_value = distrib(gen);

    return std::to_string(value) + "_" + std::to_string(random_value);
}

std::filesystem::path getDefaultUserDir()
{
    static std::filesystem::path userDir;
    if (userDir.empty())
    {
        char const* cacheDir = getenv("TRTLLM_DG_CACHE_DIR");
        if (cacheDir)
        {
            userDir = cacheDir;
            std::filesystem::create_directories(userDir);
        }
        else
        {
#ifdef _WIN32
            char const* appData = getenv("APPDATA");
            if (appData)
            {
                userDir = std::filesystem::path(appData) / "tensorrt_llm";
            }
            else
            {
                userDir = std::filesystem::temp_directory_path() / "tensorrt_llm";
            }
#else
            char const* homeDir = getenv("HOME");
            if (homeDir)
            {
                userDir = std::filesystem::path(homeDir) / ".tensorrt_llm";
            }
            else
            {
                userDir = std::filesystem::temp_directory_path() / "tensorrt_llm";
            }
#endif
        }
    }
    return userDir;
}

inline std::filesystem::path getTmpDir()
{
    return getDefaultUserDir() / "tmp";
}

inline std::filesystem::path getCacheDir()
{
    return getDefaultUserDir() / "cache";
}

inline std::vector<std::string> getNvccCompilerCommand()
{
    char const* envCompiler = getenv("TRTLLM_DG_NVCC_COMPILER");
    if (envCompiler != nullptr && envCompiler[0] != '\0')
    {
#if !defined(_WIN32)
        std::vector<std::string> parsed;
        std::string parseError;
        if (!detail::parseNvccCompilerCommand(envCompiler, parsed, &parseError))
        {
            std::string const message = "NVCC compilation failed: " + parseError;
            TLLM_LOG_ERROR("%s", message.c_str());
            throw std::runtime_error(message);
        }
        return parsed;
#else
        return {envCompiler};
#endif
    }

    char const* cudaHome = getenv("CUDA_HOME");
    if (cudaHome != nullptr && cudaHome[0] != '\0')
    {
        std::filesystem::path cudaPath(cudaHome);
#ifdef _WIN32
        return {(cudaPath / "bin" / "nvcc.exe").string()};
#else
        return {(cudaPath / "bin" / "nvcc").string()};
#endif
    }
#ifdef _WIN32
    return {"nvcc.exe"};
#else
    return {"nvcc"};
#endif
}

inline tensorrt_llm::common::JitIncludeDirsResult const& getRequiredJitIncludeDirsResult()
{
    static tensorrt_llm::common::JitIncludeDirsResult const sIncludeDirsResult = []()
    {
        auto result = tensorrt_llm::common::resolveDeepGemmIncludeDirs(
            tensorrt_llm::common::resolveTensorrtLlmPackageLocation(), kJitUseNvcc);
        if (!result.found())
        {
            std::string const prefix = kJitUseNvcc ? "NVCC compilation failed: " : "NVRTC compilation failed: ";
            std::string const message = prefix
                + (result.errorDetail.empty() ? "DeepGEMM JIT include directories could not be resolved"
                                              : result.errorDetail);
            TLLM_LOG_ERROR("%s", message.c_str());
            throw std::runtime_error(message);
        }
        return result;
    }();
    return sIncludeDirsResult;
}

inline std::vector<std::filesystem::path> const& getRequiredJitIncludeDirs()
{
    return getRequiredJitIncludeDirsResult().includeDirs;
}

std::string generateKernel(uint32_t const shape_n, uint32_t const shape_k, uint32_t const block_m,
    uint32_t const block_n, uint32_t const block_k, uint32_t const num_groups, uint32_t const num_stages,
    uint32_t const num_tma_multicast, deep_gemm::GemmType const gemm_type, bool swapAB = false)
{
    constexpr uint32_t kNumTMAThreads = 128;
    constexpr uint32_t kNumMathThreadsPerGroup = 128;

    std::string input_type;
    if (!swapAB)
    {
        switch (gemm_type)
        {
        case deep_gemm::GemmType::Normal: input_type = "NormalSchedulerInput"; break;
        case deep_gemm::GemmType::GroupedContiguous: input_type = "GroupedContiguousSchedulerInput"; break;
        case deep_gemm::GemmType::GroupedMasked: input_type = "GroupedMaskedSchedulerInput"; break;
        case deep_gemm::GemmType::GroupedWithOffset: input_type = "GroupedWithOffsetSchedulerInput"; break;
        case deep_gemm::GemmType::StridedBatched: input_type = "StridedBatchedSchedulerInput"; break;
        default: throw std::runtime_error("Unsupported gemm type");
        }
    }
    else
    {
        switch (gemm_type)
        {
        case deep_gemm::GemmType::Normal: input_type = "NormalSchedulerInputSwapAB"; break;
        case deep_gemm::GemmType::GroupedWithOffset: input_type = "GroupedWithOffsetSchedulerInputSwapAB"; break;
        default: throw std::runtime_error("Unsupported gemm type");
        }
    }

    // Modify kernel name based on swapAB to determine which kernel function to use
    std::string kernel_name = swapAB ? "fp8_gemm_kernel_swapAB" : "fp8_gemm_kernel";
    std::string scheduler_name = swapAB ? "SchedulerSelectorSwapAB" : "SchedulerSelector";

    // Create the kernel source code using raw string literal
    std::string code = R"(
#ifdef __CUDACC_RTC__
#ifndef NVRTC_JIT_COMPILATION
#define NVRTC_JIT_COMPILATION
#endif

#include <deep_gemm/nvrtc_std.cuh>

#else

#include <string>
#include <cuda.h>

#endif

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <deep_gemm/nvrtc_cutlass.cuh>
#include <deep_gemm/fp8_gemm_impl.cuh>

using namespace deep_gemm;

using SchedulerType =
typename )"
        + scheduler_name + R"(<GemmType::)" + gemm_type_to_string(gemm_type) + R"(, )" + std::to_string(shape_n)
        + R"(, )" + std::to_string(shape_k) + R"(, )" + std::to_string(block_m) + R"(, )" + std::to_string(block_n)
        + R"(, )" + std::to_string(block_k) + R"(, )" + std::to_string(num_groups) + R"(, )"
        + std::to_string(num_tma_multicast) + R"(>::type;

__global__ void dummy_kernel() {
  void *ptr = (void *)&)"
        + kernel_name + R"(<)" + std::to_string(shape_n) + R"(, )" + std::to_string(shape_k) + R"(, )"
        + std::to_string(block_m) + R"(, )" + std::to_string(block_n) + R"(, )" + std::to_string(block_k) + R"(, )"
        + std::to_string(num_groups) + R"(, )" + std::to_string(num_stages) + R"(, )" + std::to_string(kNumTMAThreads)
        + R"(, )" + std::to_string(kNumMathThreadsPerGroup) + R"(, )" + std::to_string(num_tma_multicast)
        + R"(, SchedulerType, )" + input_type + R"(>;
}
)";

    return code;
}

/**
 * C++ implementation of the Compiler class
 * Compiles CUDA code into CUBINs
 */
class Compiler
{
public:
    // Get singleton instance
    static Compiler& getInstance()
    {
        static Compiler instance;
        return instance;
    }

    // Build function
    Runtime* build(uint32_t const shape_n, uint32_t const shape_k, uint32_t const block_m, uint32_t const block_n,
        uint32_t const block_k, uint32_t const num_groups, uint32_t const num_stages, uint32_t const num_tma_multicast,
        deep_gemm::GemmType const gemm_type, bool swapAB = false)
    {
        int sm_version = tensorrt_llm::common::getSMVersion();
        if (sm_version != 90)
        {
            TLLM_THROW(
                "DeepGEMM only supports Hopper (SM90) architectures, but current device compute "
                "capability is %d.",
                sm_version);
        }

        // Build signature - simplified, no MD5 calculation
        std::string name = std::string(swapAB ? "gemm_swapAB_" : "gemm_") + std::to_string(shape_n) + "_"
            + std::to_string(shape_k) + "_" + std::to_string(block_m) + "_" + std::to_string(block_n) + "_"
            + std::to_string(block_k) + "_" + std::to_string(num_groups) + "_" + std::to_string(num_stages)
            + std::to_string(num_groups) + "_" + std::to_string(num_stages) + "_" + std::to_string(num_tma_multicast)
            + "_" + gemm_type_to_string(gemm_type);
        std::filesystem::path path = getCacheDir() / name;

        // Check runtime cache or file system hit
        auto& runtimeCache = getGlobalRuntimeCache();
        Runtime* cachedRuntime = runtimeCache[path.string()];
        if (cachedRuntime != nullptr)
        {
            if (kJitDebugging)
            {
                TLLM_LOG_INFO("Using cached JIT runtime %s during build", name.c_str());
            }
            return cachedRuntime;
        }

        auto const& includeDirsResult = getRequiredJitIncludeDirsResult();
        auto const& includeDirs = includeDirsResult.includeDirs;

        // Compiler flags
        std::vector<std::string> flags
            = {"-std=c++17", "--gpu-architecture=sm_90a", "--ptxas-options=-allow-expensive-optimizations=true",
                "--ptxas-options=--register-usage-level=10", "--diag-suppress=161,174,177,940",
                "-D__FORCE_INCLUDE_CUDA_FP16_HPP_FROM_FP16_H__=1", "-D__FORCE_INCLUDE_CUDA_BF16_HPP_FROM_BF16_H__=1"};

        if (kJitUseNvcc)
        {
            flags.push_back("-O3");
            flags.push_back("-cubin");
            flags.push_back("--expt-relaxed-constexpr");
            flags.push_back("--expt-extended-lambda");

            std::vector<std::string> cxxFlags = {"-fPIC", "-O3", "-Wno-deprecated-declarations", "-Wno-abi"};
            std::string cxxFlagsStr = "--compiler-options=";
            for (size_t i = 0; i < cxxFlags.size(); ++i)
            {
                cxxFlagsStr += cxxFlags[i];
                if (i < cxxFlags.size() - 1)
                {
                    cxxFlagsStr += ",";
                }
            }
            flags.push_back(cxxFlagsStr);
        }
        else
        {
            flags.push_back("-default-device");
        }

        std::filesystem::path tmpPath = getTmpDir() / (name + "_" + generateUniqueId());
        std::filesystem::path cubinPath = path / kKernelName;
        std::filesystem::path tmpCubinPath = tmpPath / kKernelName;

        struct ScopedTempDirCleanup
        {
            std::filesystem::path dir;
            bool active{false};

            ~ScopedTempDirCleanup()
            {
                if (!active)
                {
                    return;
                }
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
                if (ec)
                {
                    TLLM_LOG_ERROR("Warning: Failed to clean up temporary directory %s: %s", dir.string().c_str(),
                        ec.message().c_str());
                }
            }
        } tmpDirGuard{tmpPath, false};

        // Create the target directory if it doesn't exist
        if (kJitUseNvcc || kJitDumpCubin)
        {
            std::filesystem::create_directories(tmpPath);
            tmpDirGuard.active = true;
            std::filesystem::create_directories(path);
        }

        for (auto const& dir : includeDirs)
        {
            flags.push_back("-I" + dir.string());
        }

        // Print options if debug enabled
        if (kJitDebugging)
        {
            TLLM_LOG_INFO("Compiling JIT runtime %s with options: ", name.c_str());
            for (auto const& flag : flags)
            {
                TLLM_LOG_INFO("%s ", flag.c_str());
            }
            TLLM_LOG_INFO("\n");
        }

        std::string code = generateKernel(
            shape_n, shape_k, block_m, block_n, block_k, num_groups, num_stages, num_tma_multicast, gemm_type, swapAB);

        if (kJitDebugging)
        {
            TLLM_LOG_INFO("Generated kernel code:\n%s", code.c_str());
        }

        std::unique_ptr<Runtime> prevalidatedRuntime;
        if (kJitUseNvcc)
        {
            std::filesystem::path tmpSrcPath = tmpPath / "kernel.cu";

            // Write files
            std::ofstream srcFile(tmpSrcPath);
            srcFile << code;
            srcFile.close();

            // Build command
            std::vector<std::string> command = getNvccCompilerCommand();
            command.push_back(tmpSrcPath.string());
            command.push_back("-o");
            command.push_back(tmpCubinPath.string());
            command.insert(command.end(), flags.begin(), flags.end());

            // Time the compilation
            auto start = std::chrono::high_resolution_clock::now();
            std::string result;

#if !defined(_WIN32)
            bool nvccStatusUnavailable = false;
            int const nvccExitCode = tensorrt_llm::common::runCommandWithInheritedFds(
                command, includeDirsResult.inheritedDirFd, &result, &nvccStatusUnavailable);
#else
            bool const nvccStatusUnavailable = false;
            int const nvccExitCode = detail::runCommandWithPopen(
                command, [](char const* cmdLine, char const* mode) { return _popen(cmdLine, mode); },
                [](FILE* stream) { return _pclose(stream); }, &result);
#endif
            if (kJitDebugging)
            {
                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
                TLLM_LOG_INFO("NVCC compilation took %d ms", duration.count());
                TLLM_LOG_INFO("Compilation log:\n%s", result.c_str());
            }
            bool nvccSucceeded = (nvccExitCode == 0);
            std::string cubinValidationError;
            if (!nvccSucceeded && nvccStatusUnavailable)
            {
                std::error_code ec;
                if (!std::filesystem::is_regular_file(tmpCubinPath, ec) || ec)
                {
                    cubinValidationError = "no cubin file produced";
                }
                else
                {
                    prevalidatedRuntime
                        = Runtime::tryCreateFromCubinFile(path.string(), tmpCubinPath, gemm_type, cubinValidationError);
                    nvccSucceeded = (prevalidatedRuntime != nullptr);
                }
            }
            if (!nvccSucceeded)
            {
                std::string message = detail::formatNvccFailureMessage(
                    nvccExitCode, std::move(result), nvccStatusUnavailable, cubinValidationError);
#if !defined(_WIN32)
                if (nvccExitCode == 127 && !command.empty() && detail::looksLikeEnvAssignment(command.front()))
                {
                    message += " (if you intended to set an environment variable, use an explicit wrapper such as 'env "
                               "CCACHE_DISABLE=1 ccache nvcc')";
                }
#endif
                TLLM_LOG_ERROR("%s", message.c_str());
                throw std::runtime_error(message);
            }
        }
        else
        {
            nvrtcProgram prog = nullptr;
            CHECK_NVRTC(nvrtcCreateProgram(&prog, code.c_str(), "kernel.cu", 0, nullptr, nullptr));

            struct ScopedNvrtcProgram
            {
                nvrtcProgram* program;

                ~ScopedNvrtcProgram()
                {
                    if (program != nullptr && *program != nullptr)
                    {
                        (void) nvrtcDestroyProgram(program);
                    }
                }
            } progGuard{&prog};

            std::vector<char const*> options;
            for (auto const& flag : flags)
            {
                options.push_back(flag.c_str());
            }

            // Time the compilation
            auto start = std::chrono::high_resolution_clock::now();
            nvrtcResult compileResult = nvrtcCompileProgram(prog, options.size(), options.data());

            std::string compileLog;
            if (kJitDebugging || compileResult != NVRTC_SUCCESS)
            {
                size_t logSize = 0;
                if (nvrtcGetProgramLogSize(prog, &logSize) == NVRTC_SUCCESS && logSize > 1)
                {
                    std::vector<char> logBuffer(logSize, '\0');
                    if (nvrtcGetProgramLog(prog, logBuffer.data()) == NVRTC_SUCCESS)
                    {
                        compileLog.assign(logBuffer.data());
                        while (!compileLog.empty()
                            && (compileLog.back() == '\n' || compileLog.back() == '\r' || compileLog.back() == ' '))
                        {
                            compileLog.pop_back();
                        }
                    }
                }
            }

            if (kJitDebugging)
            {
                auto end = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
                TLLM_LOG_INFO("NVRTC compilation took %d ms", duration.count());
                TLLM_LOG_INFO("Compilation log:\n%s", compileLog.c_str());
            }

            // Check if compilation succeeded
            if (compileResult != NVRTC_SUCCESS)
            {
                std::string message = "NVRTC compilation failed";
                if (!compileLog.empty())
                {
                    message += ": " + compileLog;
                }
                TLLM_LOG_ERROR("%s", message.c_str());
                throw std::runtime_error(message);
            }

            // Save CUBIN to a file
            size_t cubinSize;
            CHECK_NVRTC(nvrtcGetCUBINSize(prog, &cubinSize));
            std::vector<char> cubin(cubinSize);
            CHECK_NVRTC(nvrtcGetCUBIN(prog, cubin.data()));

            // Cache the runtime in memory by default
            if (!kJitDumpCubin)
            {
                auto runtime = std::make_unique<Runtime>(path.string(), cubin, gemm_type);
                Runtime* result = runtime.get();
                runtimeCache.set(path.string(), std::move(runtime));
                if (kJitDebugging)
                {
                    TLLM_LOG_INFO("Successfully cached JIT runtime %s in memory", name.c_str());
                }
                return result;
            }

            std::ofstream cubinFile(tmpCubinPath.string(), std::ios::binary);
            cubinFile.write(cubin.data(), static_cast<std::streamsize>(cubinSize));
            cubinFile.close();
        }

        // Copy the source and compiled files to the cache directory
        try
        {
            // Rename (atomic operation) to final locations
            std::filesystem::rename(tmpCubinPath, cubinPath);
            if (kJitDebugging)
            {
                TLLM_LOG_INFO("Successfully copied kernel files to cache directory: %s", path.string().c_str());
            }
        }
        catch (std::exception const& e)
        {
            TLLM_LOG_ERROR("Warning: Failed to copy kernel files to cache: %s", e.what());
        }

        // Create runtime and cache it (reusing prevalidatedRuntime if already loaded on ECHILD)
        auto runtime = prevalidatedRuntime ? std::move(prevalidatedRuntime)
                                           : std::make_unique<Runtime>(path.string(), std::vector<char>(), gemm_type);
        Runtime* result = runtime.get();
        runtimeCache.set(path.string(), std::move(runtime));
        return result;
    }

private:
    // Private constructor for singleton pattern
    Compiler()
    {
        // Create necessary directories
        if (kJitUseNvcc || kJitDumpCubin)
        {
            std::filesystem::create_directories(getTmpDir());
            std::filesystem::create_directories(getCacheDir());
        }
    }

    // Delete copy constructor and assignment operator
    Compiler(Compiler const&) = delete;
    Compiler& operator=(Compiler const&) = delete;
};

// Global function to access the Compiler singleton
inline Compiler& getGlobalCompiler()
{
    return Compiler::getInstance();
}

} // namespace deep_gemm::jit
