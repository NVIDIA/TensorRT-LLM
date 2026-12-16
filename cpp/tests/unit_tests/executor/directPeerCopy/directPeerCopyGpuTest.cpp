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

// Two processes on GPU 0: this test process is the copying agent ("ctx"); it starts itself again as the exporting
// agent ("gen", the receiver), which allocates a VMM pool, exports it, and checks every byte the copies wrote. The
// two talk over pipes. The tests skip only when the CUDA driver is older than direct peer copy needs, or when the
// device cannot export the handle type. A FABRIC pool also needs an IMEX channel, which no device attribute shows:
// the FABRIC test skips when the receiver cannot export one. On a device that can export POSIX_FD handles, every
// failure to create the transport or to export the pool fails the test.

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopyImpl.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/exportBlob.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

using namespace std::chrono_literals;
using namespace tensorrt_llm::executor::kv_cache;
using namespace tensorrt_llm::executor::kv_cache::direct;

namespace
{

constexpr char kReceiverEnv[] = "DPC_GPU_TEST_RECEIVER";
constexpr std::size_t kPoolChunks = 64;

// Receiver commands.
constexpr char kZero = 'Z';
constexpr char kCheck = 'C';
constexpr char kFree = 'F';
constexpr char kFreeBytes = 'M';
constexpr char kExit = 'X';

bool writeAll(int fd, void const* data, std::size_t bytes)
{
    auto const* p = static_cast<char const*>(data);
    while (bytes > 0)
    {
        ssize_t const n = ::write(fd, p, bytes);
        if (n <= 0)
        {
            return false;
        }
        p += n;
        bytes -= static_cast<std::size_t>(n);
    }
    return true;
}

bool readAll(int fd, void* data, std::size_t bytes)
{
    auto* p = static_cast<char*>(data);
    while (bytes > 0)
    {
        ssize_t const n = ::read(fd, p, bytes);
        if (n <= 0)
        {
            return false;
        }
        p += n;
        bytes -= static_cast<std::size_t>(n);
    }
    return true;
}

template <typename T>
bool writeValue(int fd, T const& value)
{
    return writeAll(fd, &value, sizeof(T));
}

template <typename T>
bool readValue(int fd, T& value)
{
    return readAll(fd, &value, sizeof(T));
}

//! The byte expected at pool offset `offset` after a copy tagged `seed`.
std::uint8_t pattern(std::uint64_t seed, std::uint64_t offset)
{
    std::uint64_t x = offset * 0x9E3779B97F4A7C15ULL + seed;
    x ^= x >> 29;
    return static_cast<std::uint8_t>(x | 1U);
}

struct Range
{
    std::uint64_t offset;
    std::uint64_t bytes;
};

//! The receiver process: export a VMM pool and answer commands until kExit.
int runReceiver(char const* spec)
{
    int in = -1;
    int out = -1;
    char type[16] = {};
    if (std::sscanf(spec, "%d,%d,%15s", &in, &out, type) != 3)
    {
        return 2;
    }
    bool const fabric = std::strcmp(type, "fabric") == 0;
    std::string blob;
    auto reportExport = [&]
    {
        std::uint64_t const length = blob.size();
        return writeValue(out, length) && writeAll(out, blob.data(), blob.size());
    };
    if (cudaSetDevice(0) != cudaSuccess || cudaFree(nullptr) != cudaSuccess)
    {
        return reportExport() ? 3 : 4;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    prop.requestedHandleTypes = fabric ? CU_MEM_HANDLE_TYPE_FABRIC : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    std::size_t chunk = 0;
    CUdeviceptr pool = 0;
    std::vector<CUmemGenericAllocationHandle> handles(kPoolChunks);
    bool ok = cuMemGetAllocationGranularity(&chunk, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS
        && cuMemAddressReserve(&pool, kPoolChunks * chunk, chunk, 0, 0) == CUDA_SUCCESS;
    for (std::size_t i = 0; ok && i < kPoolChunks; ++i)
    {
        ok = cuMemCreate(&handles[i], chunk, &prop, 0) == CUDA_SUCCESS
            && cuMemMap(pool + i * chunk, chunk, 0, handles[i], 0) == CUDA_SUCCESS;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = 0;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    std::size_t const poolBytes = kPoolChunks * chunk;
    ok = ok && cuMemSetAccess(pool, poolBytes, &access, 1) == CUDA_SUCCESS;
    DirectPeerCopyConfig config;
    config.enable = true;
    auto gen = ok ? DirectPeerCopy::create(config, "gpu-test-gen", 0) : nullptr;
    RegisterDescs const descs(MemoryType::kVRAM, {MemoryDesc(pool, poolBytes, 0)});
    if (gen)
    {
        gen->onRegisterMemory(descs);
        blob = gen->localExport();
    }
    if (!reportExport() || blob.empty())
    {
        return 5;
    }
    std::vector<std::uint8_t> host(poolBytes);
    bool poolFreed = false;
    while (true)
    {
        char command = 0;
        if (!readValue(in, command) || command == kExit)
        {
            break;
        }
        if (command == kZero)
        {
            std::uint8_t const done = cudaMemset(reinterpret_cast<void*>(pool), 0, poolBytes) == cudaSuccess
                && cudaDeviceSynchronize() == cudaSuccess;
            writeValue(out, done);
        }
        else if (command == kCheck)
        {
            std::uint64_t seed = 0;
            std::uint32_t count = 0;
            readValue(in, seed);
            readValue(in, count);
            std::vector<Range> ranges(count);
            readAll(in, ranges.data(), count * sizeof(Range));
            std::vector<std::uint8_t> expected(poolBytes, 0);
            for (auto const& range : ranges)
            {
                for (std::uint64_t i = 0; i < range.bytes; ++i)
                {
                    expected[range.offset + i] = pattern(seed, range.offset + i);
                }
            }
            std::uint64_t mismatches = poolBytes;
            if (cudaMemcpy(host.data(), reinterpret_cast<void*>(pool), poolBytes, cudaMemcpyDeviceToHost)
                == cudaSuccess)
            {
                mismatches = 0;
                for (std::size_t i = 0; i < poolBytes; ++i)
                {
                    mismatches += host[i] != expected[i] ? 1 : 0;
                }
            }
            writeValue(out, mismatches);
        }
        else if (command == kFree || command == kFreeBytes)
        {
            if (command == kFree && !poolFreed)
            {
                (void) gen->onDeregisterMemory(descs);
                (void) cuMemUnmap(pool, poolBytes);
                for (auto handle : handles)
                {
                    (void) cuMemRelease(handle);
                }
                (void) cuMemAddressFree(pool, poolBytes);
                poolFreed = true;
            }
            std::size_t freeBytes = 0;
            std::size_t totalBytes = 0;
            (void) cudaMemGetInfo(&freeBytes, &totalBytes);
            writeValue(out, static_cast<std::uint64_t>(freeBytes));
        }
    }
    (void) gen->shutdown(5000ms);
    return 0;
}

//! A receiver child process exporting a pool with one handle type.
class Receiver
{
public:
    explicit Receiver(char const* handleType)
    {
        int toChild[2];
        int fromChild[2];
        if (::pipe(toChild) != 0 || ::pipe(fromChild) != 0)
        {
            return;
        }
        std::string const spec = std::string(kReceiverEnv) + "=" + std::to_string(toChild[0]) + ","
            + std::to_string(fromChild[1]) + "," + handleType;
        std::vector<char*> env;
        for (char** e = environ; *e != nullptr; ++e)
        {
            env.push_back(*e);
        }
        env.push_back(const_cast<char*>(spec.c_str()));
        env.push_back(nullptr);
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addclose(&actions, toChild[1]);
        posix_spawn_file_actions_addclose(&actions, fromChild[0]);
        char program[] = "directPeerCopyGpuTest";
        char* argv[] = {program, nullptr};
        bool const spawned = ::posix_spawn(&mPid, "/proc/self/exe", &actions, nullptr, argv, env.data()) == 0;
        posix_spawn_file_actions_destroy(&actions);
        ::close(toChild[0]);
        ::close(fromChild[1]);
        mOut = toChild[1];
        mIn = fromChild[0];
        std::uint64_t length = 0;
        if (spawned && readValue(mIn, length))
        {
            mExport.resize(length);
            (void) readAll(mIn, mExport.data(), length);
        }
    }

    ~Receiver()
    {
        if (mOut >= 0)
        {
            (void) writeValue(mOut, kExit);
            ::close(mOut);
        }
        if (mIn >= 0)
        {
            ::close(mIn);
        }
        if (mPid > 0)
        {
            int status = 0;
            ::waitpid(mPid, &status, 0);
        }
    }

    Receiver(Receiver const&) = delete;
    Receiver& operator=(Receiver const&) = delete;

    [[nodiscard]] std::string const& exportBlob() const
    {
        return mExport;
    }

    [[nodiscard]] bool zero()
    {
        std::uint8_t done = 0;
        return writeValue(mOut, kZero) && readValue(mIn, done) && done != 0;
    }

    [[nodiscard]] std::uint64_t mismatches(std::uint64_t seed, std::vector<Range> const& ranges)
    {
        std::uint64_t result = ~0ULL;
        auto const count = static_cast<std::uint32_t>(ranges.size());
        (void) (writeValue(mOut, kCheck) && writeValue(mOut, seed) && writeValue(mOut, count)
            && writeAll(mOut, ranges.data(), ranges.size() * sizeof(Range)) && readValue(mIn, result));
        return result;
    }

    //! Free the pool (kFree) or not (kFreeBytes); returns the device's free bytes after.
    [[nodiscard]] std::uint64_t freeBytes(char command)
    {
        std::uint64_t bytes = 0;
        (void) (writeValue(mOut, command) && readValue(mIn, bytes));
        return bytes;
    }

private:
    pid_t mPid{-1};
    int mIn{-1};
    int mOut{-1};
    std::string mExport;
};

//! One copy: (source offset, destination offset in the receiver pool, bytes).
struct Piece
{
    std::uint64_t src;
    std::uint64_t dst;
    std::uint64_t bytes;
};

//! Whether device 0 can export handles of `attribute`.
bool exportsHandles(CUdevice_attribute attribute)
{
    int supported = 0;
    return cuDeviceGetAttribute(&supported, attribute, 0) == CUDA_SUCCESS && supported != 0;
}

class DirectPeerCopyGpuTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        {
            GTEST_SKIP() << "no GPU";
        }
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        int driver = 0;
        ASSERT_EQ(cuDriverGetVersion(&driver), CUDA_SUCCESS);
        if (driver < kMinDriverVersion)
        {
            GTEST_SKIP() << "CUDA driver " << driver << " is older than " << kMinDriverVersion;
        }
        ASSERT_EQ(cudaMalloc(&mSource, kSourceBytes), cudaSuccess);
    }

    void TearDown() override
    {
        if (mSource != nullptr)
        {
            (void) cudaFree(mSource);
        }
    }

    //! Copy `pieces` with an agent using `method`; the receiver checks every byte of its pool.
    void copyAndCheck(Receiver& receiver, DirectPeerCopyMethod method, std::vector<Piece> const& pieces,
        std::uint64_t seed, bool expectKernel)
    {
        DirectPeerCopyConfig config;
        config.enable = true;
        config.copyMethod = method;
        auto ctx = DirectPeerCopy::create(config, "gpu-test-ctx", 0);
        ASSERT_NE(ctx, nullptr);
        ctx->onRegisterMemory(
            RegisterDescs(MemoryType::kVRAM, {MemoryDesc(reinterpret_cast<std::uintptr_t>(mSource), kSourceBytes, 0)}));
        auto const exported = decodeExport(receiver.exportBlob());
        ASSERT_TRUE(exported.has_value());
        std::uint64_t const poolBase = exported->regions.at(0).base;
        ctx->onLoadRemoteAgent("gen", receiver.exportBlob());
        auto const deadline = std::chrono::steady_clock::now() + 30s;
        while (!ctx->peerReady("gen") && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(5ms);
        }
        ASSERT_TRUE(ctx->peerReady("gen")) << "import did not finish";

        std::vector<std::uint8_t> host(kSourceBytes, 0);
        std::vector<MemoryDesc> srcs;
        std::vector<MemoryDesc> dsts;
        std::vector<Range> ranges;
        for (auto const& piece : pieces)
        {
            for (std::uint64_t i = 0; i < piece.bytes; ++i)
            {
                host[piece.src + i] = pattern(seed, piece.dst + i);
            }
            srcs.emplace_back(reinterpret_cast<std::uintptr_t>(mSource) + piece.src, piece.bytes, 0);
            dsts.emplace_back(poolBase + piece.dst, piece.bytes, 0);
            ranges.push_back(Range{piece.dst, piece.bytes});
        }
        ASSERT_EQ(cudaMemcpy(mSource, host.data(), kSourceBytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_TRUE(receiver.zero());
        auto status = ctx->trySubmit(TransferRequest(
            TransferOp::kWRITE, TransferDescs(MemoryType::kVRAM, srcs), TransferDescs(MemoryType::kVRAM, dsts), "gen"));
        ASSERT_NE(status, nullptr) << "fallbacks: " << ctx->stats().fallbacks.size();
        ASSERT_EQ(status->wait(10000), TransferState::kSUCCESS) << status->getLastStatusStr();
        EXPECT_TRUE(status->release());
        EXPECT_EQ(receiver.mismatches(seed, ranges), 0U);
        auto const stats = ctx->stats();
        EXPECT_EQ(stats.smKernelSubmits, expectKernel ? 1U : 0U);
        EXPECT_EQ(stats.copyEngineSubmits, expectKernel ? 0U : 1U);
        EXPECT_TRUE(ctx->shutdown(5000ms));
    }

    void runCopies(char const* handleType)
    {
        Receiver receiver(handleType);
        if (receiver.exportBlob().empty())
        {
            ASSERT_STRNE(handleType, "posix_fd") << "the receiver exported no POSIX_FD pool";
            GTEST_SKIP() << "the receiver cannot export a FABRIC pool: no IMEX channel";
        }
        // Head slices: 8 KiB sources packed, destinations every 24 KiB, across chunk boundaries. Auto picks the
        // SM kernel.
        std::vector<Piece> slices;
        for (std::uint64_t i = 0; i < 2048; ++i)
        {
            slices.push_back(Piece{i * (8 << 10), i * (24 << 10) + 4096, 8 << 10});
        }
        copyAndCheck(receiver, DirectPeerCopyMethod::kAUTO, slices, 1, /*expectKernel=*/true);
        // Whole blocks: 1 MiB segments at scattered destinations. Auto picks the copy engine.
        std::vector<Piece> blocks;
        for (std::uint64_t i = 0; i < 24; ++i)
        {
            blocks.push_back(Piece{i << 20, ((i * 37) % 120) << 20, 1 << 20});
        }
        copyAndCheck(receiver, DirectPeerCopyMethod::kAUTO, blocks, 2, /*expectKernel=*/false);
        // Forced methods, each on the other's pattern.
        copyAndCheck(receiver, DirectPeerCopyMethod::kCOPY_ENGINE, slices, 3, /*expectKernel=*/false);
        copyAndCheck(receiver, DirectPeerCopyMethod::kSM_KERNEL, blocks, 4, /*expectKernel=*/true);
        // Sizes and offsets that are not 16-byte aligned take the kernel's byte path.
        std::vector<Piece> unaligned;
        for (std::uint64_t i = 0; i < 300; ++i)
        {
            unaligned.push_back(Piece{i * 5003 + 1, i * 9001 + 7, 1000 + i});
        }
        copyAndCheck(receiver, DirectPeerCopyMethod::kSM_KERNEL, unaligned, 5, /*expectKernel=*/true);
    }

    static constexpr std::size_t kSourceBytes = 64ULL << 20;
    void* mSource{nullptr};
};

} // namespace

TEST_F(DirectPeerCopyGpuTest, PosixFdCopiesAreByteExact)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export POSIX_FD handles";
    }
    runCopies("posix_fd");
}

TEST_F(DirectPeerCopyGpuTest, FabricCopiesAreByteExact)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export FABRIC handles";
    }
    runCopies("fabric");
}

TEST_F(DirectPeerCopyGpuTest, RetiringTheMappingReleasesTheReceiverMemory)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export POSIX_FD handles";
    }
    Receiver receiver("posix_fd");
    ASSERT_FALSE(receiver.exportBlob().empty());
    DirectPeerCopyConfig config;
    config.enable = true;
    auto ctx = DirectPeerCopy::create(config, "gpu-test-ctx", 0);
    ASSERT_NE(ctx, nullptr);
    ctx->onLoadRemoteAgent("gen", receiver.exportBlob());
    auto const deadline = std::chrono::steady_clock::now() + 30s;
    while (!ctx->peerReady("gen") && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
    }
    ASSERT_TRUE(ctx->peerReady("gen"));
    std::uint64_t const poolBytes = ctx->stats().mappedBytes;
    // The receiver frees its pool, but this process still maps it.
    std::uint64_t const freeWhileMapped = receiver.freeBytes(kFree);
    ctx->onInvalidateRemoteAgent("gen");
    while (ctx->stats().pendingUnmaps > 0 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
    }
    EXPECT_EQ(ctx->stats().mappedBytes, 0U);
    std::this_thread::sleep_for(100ms);
    std::uint64_t const freeAfterUnmap = receiver.freeBytes(kFreeBytes);
    EXPECT_GE(freeAfterUnmap, freeWhileMapped + poolBytes * 9 / 10);
    EXPECT_TRUE(ctx->shutdown(5000ms));
}

int main(int argc, char** argv)
{
    if (char const* spec = std::getenv(kReceiverEnv))
    {
        return runReceiver(spec);
    }
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
