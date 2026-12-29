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
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "jit_utils.cuh"
#include "scheduler.cuh"

namespace deep_gemm::jit
{

static bool kJitDebugging = []()
{
    char const* env_var = getenv("TRTLLM_DG_JIT_DEBUG");
    return env_var && (std::string(env_var) == "1" || std::string(env_var) == "true");
}();

static bool kJitUseNvcc = []()
{
    char const* env_var = getenv("TRTLLM_DG_JIT_USE_NVCC");
    return env_var && (std::string(env_var) == "1" || std::string(env_var) == "true");
}();

static bool kJitDumpCubin = []()
{
    char const* env_var = getenv("TRTLLM_DG_JIT_DUMP_CUBIN");
    return env_var && (std::string(env_var) == "1" || std::string(env_var) == "true");
}();

static std::string kKernelName = kJitUseNvcc ? "nvcc_kernel.cubin" : "nvrtc_kernel.cubin";

/**
 * C++ implementation of the Runtime class from runtime.py
 * Loads and executes JIT-compiled kernels
 */
class Runtime
{
public:
    Runtime(std::string const& path, std::vector<char> const& cubin, deep_gemm::GemmType gemm_type)
        : path_(path)
        , cubin_(cubin)
        , gemm_type_(gemm_type)
        , lib_(nullptr)
        , kernel_(nullptr)
    {
        DG_HOST_ASSERT(!cubin.empty() || isPathValid(path_));
    }

    ~Runtime()
    {
        if (lib_ != nullptr)
        {
            (void) cuLibraryUnload(lib_);
        }
    }

    static bool isPathValid(std::string const& path)
    {
        // Check if path exists and is a directory
        if (!std::filesystem::exists(path) || !std::filesystem::is_directory(path))
        {
            return false;
        }

        // Check if all necessary files exist
        return std::filesystem::exists(std::filesystem::path(path) / kKernelName);
    }

    static std::unique_ptr<Runtime> tryCreateFromCubinFile(std::string const& cachePath,
        std::filesystem::path const& cubinFilePath, deep_gemm::GemmType gemm_type, std::string& errorDetail)
    {
        ScopedCudaLibrary libGuard;
        CUkernel kernel = nullptr;
        if (!tryLoadFromFile(cubinFilePath, libGuard, kernel, errorDetail))
        {
            return nullptr;
        }
        auto runtime = std::unique_ptr<Runtime>(new Runtime(cachePath, nullptr, kernel, gemm_type));
        runtime->lib_ = libGuard.release();
        return runtime;
    }

    CUkernel getKernel()
    {
        // Load shared object if not already loaded
        if (kernel_ == nullptr)
        {
            std::string errorDetail;
            ScopedCudaLibrary libGuard;
            CUkernel kernel = nullptr;
            if (cubin_.empty())
            {
                std::filesystem::path const cubinPath = std::filesystem::path(path_) / kKernelName;
                if (!tryLoadFromFile(cubinPath, libGuard, kernel, errorDetail))
                {
                    throw std::runtime_error(errorDetail);
                }
            }
            else
            {
                CUlibrary rawLib = nullptr;
                CUresult const res
                    = cuLibraryLoadData(&rawLib, cubin_.data(), nullptr, nullptr, 0, nullptr, nullptr, 0);
                if (res != CUDA_SUCCESS)
                {
                    throw std::runtime_error(formatCudaError("cuLibraryLoadData", res));
                }
                libGuard.handle = rawLib;
                if (!selectFp8GemmKernel(libGuard.handle, kernel, errorDetail))
                {
                    throw std::runtime_error(errorDetail);
                }
            }
            lib_ = libGuard.release();
            kernel_ = kernel;
        }

        return kernel_;
    }

private:
    struct ScopedCudaLibrary
    {
        CUlibrary handle{nullptr};

        ScopedCudaLibrary() = default;

        explicit ScopedCudaLibrary(CUlibrary lib) noexcept
            : handle(lib)
        {
        }

        ScopedCudaLibrary(ScopedCudaLibrary const&) = delete;
        ScopedCudaLibrary& operator=(ScopedCudaLibrary const&) = delete;

        ~ScopedCudaLibrary()
        {
            if (handle != nullptr)
            {
                (void) cuLibraryUnload(handle);
            }
        }

        CUlibrary release() noexcept
        {
            CUlibrary const released = handle;
            handle = nullptr;
            return released;
        }
    };

    Runtime(std::string const& path, CUlibrary lib, CUkernel kernel, deep_gemm::GemmType gemm_type)
        : path_(path)
        , lib_(lib)
        , kernel_(kernel)
        , gemm_type_(gemm_type)
    {
    }

    static std::string formatCudaError(char const* step, CUresult const res)
    {
        char const* errStr = nullptr;
        if (cuGetErrorString(res, &errStr) != CUDA_SUCCESS || errStr == nullptr)
        {
            return std::string(step) + " failed (CUresult " + std::to_string(static_cast<int>(res)) + ")";
        }
        return std::string(step) + " failed: " + errStr;
    }

    static bool selectFp8GemmKernel(CUlibrary lib, CUkernel& outKernel, std::string& errorDetail)
    {
        outKernel = nullptr;
        unsigned int numKernels = 0;
        CUresult res = cuLibraryGetKernelCount(&numKernels, lib);
        if (res != CUDA_SUCCESS)
        {
            errorDetail = formatCudaError("cuLibraryGetKernelCount", res);
            return false;
        }
        if (numKernels == 0)
        {
            errorDetail = "no kernels found in cubin";
            return false;
        }

        std::vector<CUkernel> kernels(numKernels);
        res = cuLibraryEnumerateKernels(kernels.data(), numKernels, lib);
        if (res != CUDA_SUCCESS)
        {
            errorDetail = formatCudaError("cuLibraryEnumerateKernels", res);
            return false;
        }

        for (auto const kernel : kernels)
        {
            char const* kernelName = nullptr;
            res = cuKernelGetName(&kernelName, kernel);
            if (res != CUDA_SUCCESS)
            {
                errorDetail = formatCudaError("cuKernelGetName", res);
                return false;
            }
            if (kernelName != nullptr && std::string_view(kernelName).find("fp8_gemm_kernel") != std::string_view::npos)
            {
                outKernel = kernel;
                return true;
            }
        }

        errorDetail = "Failed to find fp8_gemm_kernel";
        return false;
    }

    static bool tryLoadFromFile(std::filesystem::path const& cubinFilePath, ScopedCudaLibrary& outLib,
        CUkernel& outKernel, std::string& errorDetail)
    {
        outKernel = nullptr;
        std::string const pathStr = cubinFilePath.string();
        CUlibrary rawLib = nullptr;
        CUresult const res = cuLibraryLoadFromFile(&rawLib, pathStr.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0);
        if (res != CUDA_SUCCESS)
        {
            errorDetail = formatCudaError("cuLibraryLoadFromFile", res);
            return false;
        }
        ScopedCudaLibrary libGuard{rawLib};
        CUkernel kernel = nullptr;
        if (!selectFp8GemmKernel(libGuard.handle, kernel, errorDetail))
        {
            return false;
        }
        outLib.handle = libGuard.release();
        outKernel = kernel;
        return true;
    }

    std::string path_;
    std::vector<char> cubin_;
    CUlibrary lib_;
    CUkernel kernel_;
    deep_gemm::GemmType gemm_type_;
};

/**
 * C++ implementation of the RuntimeCache class from runtime.py
 * Caches Runtime instances by path
 */
class RuntimeCache
{
public:
    static RuntimeCache& getInstance()
    {
        static RuntimeCache instance;
        return instance;
    }

    Runtime* operator[](std::string const& path)
    {
        // Check if already in cache
        auto it = cache_.find(path);
        if (it != cache_.end())
        {
            return it->second.get();
        }

        // Check if already compiled
        if (Runtime::isPathValid(path))
        {
            // Parse path to get gemm type
            std::string gemm_type_str = path.substr(path.find_last_of('_') + 1);
            deep_gemm::GemmType gemm_type;
            if (gemm_type_str == "Normal")
            {
                gemm_type = deep_gemm::GemmType::Normal;
            }
            else if (gemm_type_str == "GroupedWithOffset")
            {
                gemm_type = deep_gemm::GemmType::GroupedWithOffset;
            }
            else if (gemm_type_str == "StridedBatched")
            {
                gemm_type = deep_gemm::GemmType::StridedBatched;
            }
            else
            {
                throw std::runtime_error("Unsupported gemm type: " + gemm_type_str);
            }

            auto runtime = std::make_unique<Runtime>(path, std::vector<char>(), gemm_type);
            Runtime* result = runtime.get();
            cache_[path] = std::move(runtime);
            return result;
        }

        return nullptr;
    }

    void set(std::string const& path, std::unique_ptr<Runtime>&& runtime)
    {
        cache_[path] = std::move(runtime);
    }

private:
    // Private constructor for singleton pattern
    RuntimeCache() = default;

    // Delete copy constructor and assignment operator
    RuntimeCache(RuntimeCache const&) = delete;
    RuntimeCache& operator=(RuntimeCache const&) = delete;

    std::unordered_map<std::string, std::unique_ptr<Runtime>> cache_;
};

// Global function to access the singleton
RuntimeCache& getGlobalRuntimeCache()
{
    return RuntimeCache::getInstance();
}

} // namespace deep_gemm::jit
