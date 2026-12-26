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

#include <benchmark/benchmark.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
using Bytes = std::vector<uint8_t>;

constexpr uint32_t kGroupSize = 256;
constexpr uint32_t kCodeBytes = 224;
constexpr uint32_t kDictionarySize = 128;
constexpr uint8_t kEscape = 127;
constexpr uint32_t kThreads = 256;
constexpr size_t kMaxInputBytes = 1U << 30;

void checkCuda(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

// Return an empty vector when a raw transfer uses fewer or equal bytes.
Bytes pack(Bytes const& input)
{
    if (input.size() > kMaxInputBytes)
    {
        throw std::invalid_argument("The input exceeds the benchmark size limit");
    }
    size_t const groups = (input.size() + kGroupSize - 1) / kGroupSize;
    size_t const headerSize = kDictionarySize + groups * sizeof(uint32_t);
    size_t const fixedSize = headerSize + groups * kCodeBytes;
    if (fixedSize >= input.size())
    {
        return {};
    }

    std::array<uint32_t, 256> counts{};
    for (auto byte : input)
    {
        ++counts[byte];
    }
    std::array<uint8_t, 256> values{};
    std::iota(values.begin(), values.end(), 0);
    std::partial_sort(values.begin(), values.begin() + kEscape, values.end(),
        [&](uint8_t a, uint8_t b) { return counts[a] == counts[b] ? a < b : counts[a] > counts[b]; });

    std::array<uint8_t, 256> codes;
    codes.fill(kEscape);
    size_t literals = input.size();
    for (uint8_t i = 0; i < kEscape; ++i)
    {
        codes[values[i]] = i;
        literals -= counts[values[i]];
    }
    if (fixedSize + literals >= input.size())
    {
        return {};
    }

    // Store the dictionary, one literal offset per warp, the codes and the literal bytes.
    Bytes result(fixedSize + literals);
    std::copy_n(values.begin(), kEscape, result.begin());
    uint32_t offset = 0;
    for (size_t group = 0; group < groups; ++group)
    {
        std::memcpy(result.data() + kDictionarySize + group * sizeof(offset), &offset, sizeof(offset));
        auto* const block = result.data() + headerSize + group * kCodeBytes;
        size_t const start = group * kGroupSize;
        size_t const length = std::min<size_t>(kGroupSize, input.size() - start);
        for (size_t i = 0; i < length; ++i)
        {
            uint8_t const byte = input[start + i];
            uint8_t const code = codes[byte];
            if (code == kEscape)
            {
                result[fixedSize + offset++] = byte;
            }
            if (i < kCodeBytes)
            {
                block[i] = code;
            }
            else
            {
                // The high bits of seven rows hold the eighth row of 32 codes.
                for (int bit = 0; bit < 7; ++bit)
                {
                    block[bit * 32 + i - kCodeBytes] |= ((code >> bit) & 1U) << 7;
                }
            }
        }
    }
    return result;
}

// Each warp reads one padded group. Only the final store can have inactive lanes.
__global__ void unpack(uint8_t const* input, uint8_t* output, uint32_t size, uint32_t groups)
{
    uint32_t const group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (group >= groups)
    {
        return;
    }
    uint32_t const lane = threadIdx.x % 32;
    auto const* const offsets = reinterpret_cast<uint32_t const*>(input + kDictionarySize);
    auto const* const codes = input + kDictionarySize + groups * sizeof(uint32_t);
    auto const* const literals = codes + groups * kCodeBytes;
    uint32_t offset = offsets[group];
    uint32_t index[8]{};
#pragma unroll
    for (int row = 0; row < 7; ++row)
    {
        uint8_t const code = codes[group * kCodeBytes + row * 32 + lane];
        index[row] = code & 127U;
        index[7] |= (code >> 7) << row;
    }
#pragma unroll
    for (int row = 0; row < 8; ++row)
    {
        bool const escaped = index[row] == kEscape;
        uint32_t const mask = __ballot_sync(0xffffffffU, escaped);
        uint32_t const pos = group * kGroupSize + row * 32 + lane;
        if (pos < size)
        {
            output[pos] = escaped ? literals[offset + __popc(mask & ((1U << lane) - 1))] : input[index[row]];
        }
        offset += __popc(mask);
    }
}

void runTransfer(benchmark::State& state, Bytes const& input, bool tryPacking)
{
    auto const start = std::chrono::steady_clock::now();
    auto const packed = tryPacking ? pack(input) : Bytes{};
    auto const packTime = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
    bool const encoded = !packed.empty();
    auto const& source = encoded ? packed : input;
    auto const size = static_cast<uint32_t>(input.size());
    auto const groups = (size + kGroupSize - 1) / kGroupSize;
    uint32_t const blocks = (groups * 32 + kThreads - 1) / kThreads;

    uint8_t* ptr{};
    checkCuda(cudaMallocHost(&ptr, source.size()));
    std::unique_ptr<uint8_t, decltype(&cudaFreeHost)> const host(ptr, cudaFreeHost);
    std::memcpy(host.get(), source.data(), source.size());
    checkCuda(cudaMalloc(&ptr, size));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> const output(ptr, cudaFree);
    std::unique_ptr<uint8_t, decltype(&cudaFree)> scratch(nullptr, cudaFree);
    if (encoded)
    {
        checkCuda(cudaMalloc(&ptr, source.size()));
        scratch.reset(ptr);
    }
    cudaStream_t stream{};
    checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> const streamOwner(
        stream, cudaStreamDestroy);
    cudaEvent_t begin{}, end{};
    using Event = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>;
    checkCuda(cudaEventCreate(&begin));
    Event const beginOwner(begin, cudaEventDestroy);
    checkCuda(cudaEventCreate(&end));
    Event const endOwner(end, cudaEventDestroy);

    auto transfer = [&]()
    {
        checkCuda(cudaMemcpyAsync(
            encoded ? scratch.get() : output.get(), host.get(), source.size(), cudaMemcpyHostToDevice, stream));
        if (encoded)
        {
            unpack<<<blocks, kThreads, 0, stream>>>(scratch.get(), output.get(), size, groups);
            checkCuda(cudaGetLastError());
        }
    };

    transfer();
    Bytes restored(size);
    checkCuda(cudaMemcpyAsync(restored.data(), output.get(), size, cudaMemcpyDeviceToHost, stream));
    checkCuda(cudaStreamSynchronize(stream));
    if (restored != input)
    {
        throw std::runtime_error("The transfer changed the expert weight bytes");
    }

    for (auto _ : state)
    {
        checkCuda(cudaEventRecord(begin, stream));
        transfer();
        checkCuda(cudaEventRecord(end, stream));
        checkCuda(cudaEventSynchronize(end));
        float milliseconds{};
        checkCuda(cudaEventElapsedTime(&milliseconds, begin, end));
        state.SetIterationTime(milliseconds / 1000.0);
    }

    state.counters["h2d_bytes"] = static_cast<double>(source.size());
    state.counters["device_bytes"] = static_cast<double>(input.size() + (encoded ? source.size() : 0));
    if (tryPacking)
    {
        state.counters["pack_ms"] = packTime.count();
        state.SetLabel(encoded ? "packed" : "raw fallback");
    }
    state.SetBytesProcessed(state.iterations() * static_cast<int64_t>(size));
}

Bytes readInput(char const* path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::streamoff const size = file.tellg();
    if (size <= 0 || size > static_cast<std::streamoff>(kMaxInputBytes))
    {
        throw std::runtime_error("Expected a readable weight file with 1 to 1073741824 bytes");
    }
    Bytes data(static_cast<size_t>(size));
    if (!file.seekg(0).read(reinterpret_cast<char*>(data.data()), size))
    {
        throw std::runtime_error("Cannot read the weight file");
    }
    return data;
}

void addTransfers(std::string const& name, Bytes const& data)
{
    for (bool const packWeights : {false, true})
    {
        auto const label = name + (packWeights ? "/PackOrCopy" : "/Copy");
        benchmark::RegisterBenchmark(
            label.c_str(), [&data, packWeights](benchmark::State& state) { runTransfer(state, data, packWeights); })
            ->UseManualTime()
            ->Unit(benchmark::kMicrosecond);
    }
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        benchmark::Initialize(&argc, argv);
        Bytes weights;
        Bytes skewed;
        Bytes uniform;
        if (argc == 2 && std::string(argv[1]).find("--weights=") == 0)
        {
            weights = readInput(argv[1] + std::strlen("--weights="));
            addTransfers("Expert", weights);
        }
        else if (benchmark::ReportUnrecognizedArguments(argc, argv))
        {
            return 1;
        }
        else
        {
            constexpr size_t kBytes = 8U << 20;
            std::mt19937 random(42);
            skewed.resize(kBytes + 255);
            for (auto& byte : skewed)
            {
                byte = static_cast<uint8_t>(random() % 64 == 0 ? random() % 256 : random() % 96);
            }
            uniform.resize(kBytes);
            std::iota(uniform.begin(), uniform.end(), 0U);
            if (pack(skewed).empty() || !pack(uniform).empty())
            {
                throw std::runtime_error("Expected compression for skewed bytes and a raw copy for uniform bytes");
            }
            addTransfers("Skewed", skewed);
            addTransfers("Uniform", uniform);
        }
        auto const matched = benchmark::RunSpecifiedBenchmarks();
        benchmark::Shutdown();
        return matched == 0 ? 1 : 0;
    }
    catch (std::exception const& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
