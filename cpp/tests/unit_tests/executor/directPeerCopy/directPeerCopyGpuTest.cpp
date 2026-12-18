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
// two talk over pipes. The tests skip only when the device cannot export the handle type. A FABRIC pool also needs an
// IMEX channel, which no device attribute shows: the FABRIC test skips when the receiver cannot export one. On a device
// that can export POSIX_FD handles, every failure to create the transport or to export the pool fails the test.

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopy.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/exportBlob.h"
#include "vmmPool.h"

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
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

using namespace std::chrono_literals;
using namespace tensorrt_llm::executor::kv_cache;
using namespace tensorrt_llm::executor::kv_cache::direct;
using tensorrt_llm::executor::kv_cache::direct::test::VmmPool;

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
    std::optional<VmmPool> pool;
    try
    {
        pool.emplace(kPoolChunks, fabric ? CU_MEM_HANDLE_TYPE_FABRIC : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    }
    catch (std::exception const&)
    {
        // A FABRIC pool also needs an IMEX channel. As for each failure below, report no export.
        (void) reportExport();
        return 5;
    }
    void* const base = pool->data();
    std::size_t const poolBytes = pool->bytes();
    DirectPeerCopyConfig config;
    config.enable = true;
    auto gen = DirectPeerCopy::create(config, "gpu-test-gen", 0);
    RegisterDescs const descs(MemoryType::kVRAM, {MemoryDesc(base, poolBytes, 0)});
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
    while (true)
    {
        char command = 0;
        if (!readValue(in, command) || command == kExit)
        {
            break;
        }
        if (command == kZero)
        {
            std::uint8_t const done
                = cudaMemset(base, 0, poolBytes) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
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
            if (cudaMemcpy(host.data(), base, poolBytes, cudaMemcpyDeviceToHost) == cudaSuccess)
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
            if (command == kFree && pool)
            {
                gen->onDeregisterMemory(descs);
                pool.reset();
            }
            std::size_t freeBytes = 0;
            std::size_t totalBytes = 0;
            (void) cudaMemGetInfo(&freeBytes, &totalBytes);
            writeValue(out, static_cast<std::uint64_t>(freeBytes));
        }
    }
    (void) gen->stop(5000ms);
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
        ASSERT_EQ(cudaMalloc(&mSource, kSourceBytes), cudaSuccess);
    }

    void TearDown() override
    {
        if (mSource != nullptr)
        {
            (void) cudaFree(mSource);
        }
    }

    //! Copy `pieces` with an agent using `method` and, if set, the SM kernel `kernelKind`; the receiver checks every
    //! byte of its pool.
    void copyAndCheck(Receiver& receiver, DirectPeerCopyMethod method, std::vector<Piece> const& pieces,
        std::uint64_t seed, bool expectKernel, std::optional<CopyKernelKind> kernelKind = std::nullopt)
    {
        DirectPeerCopyConfig config;
        config.enable = true;
        config.copyMethod = method;
        auto ctx = DirectPeerCopy::create(config, "gpu-test-ctx", 0, kernelKind);
        ASSERT_NE(ctx, nullptr);
        ctx->onRegisterMemory(
            RegisterDescs(MemoryType::kVRAM, {MemoryDesc(reinterpret_cast<std::uintptr_t>(mSource), kSourceBytes, 0)}));
        auto const exported = decodeExport(receiver.exportBlob());
        ASSERT_TRUE(exported.has_value());
        std::uint64_t const poolBase = exported->regions.at(0).base;
        ctx->onLoadRemoteAgent("gen", receiver.exportBlob());
        auto const deadline = std::chrono::steady_clock::now() + 30s;
        while (ctx->stats().mappedPeers < 1 && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(5ms);
        }
        ASSERT_EQ(ctx->stats().mappedPeers, 1U) << "import did not finish";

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
        ASSERT_NE(status, nullptr) << "fallbacks: " << ctx->stats().fallbacks;
        ASSERT_EQ(status->wait(10000), TransferState::kSUCCESS) << status->getLastStatusStr();
        EXPECT_TRUE(status->release());
        EXPECT_EQ(receiver.mismatches(seed, ranges), 0U);
        auto const stats = ctx->stats();
        EXPECT_EQ(stats.smKernelSubmits, expectKernel ? 1U : 0U);
        EXPECT_EQ(stats.copyEngineSubmits, expectKernel ? 0U : 1U);
        EXPECT_TRUE(ctx->stop(5000ms));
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
        // SM kernel. The plan is larger than 64 KiB. Above that size, the upload call can wait for the earlier work
        // of the upload stream.
        constexpr std::uint64_t kSlices = (64 << 10) / sizeof(CopyUnit) + 1;
        std::vector<Piece> slices;
        for (std::uint64_t i = 0; i < kSlices; ++i)
        {
            slices.push_back(Piece{i * (8 << 10), i * (24 << 10) + 4096, 8 << 10});
        }
        // Whole blocks: 1 MiB segments at scattered destinations. Auto picks the copy engine.
        std::vector<Piece> blocks;
        for (std::uint64_t i = 0; i < 24; ++i)
        {
            blocks.push_back(Piece{i << 20, ((i * 37) % 120) << 20, 1 << 20});
        }
        // One request mixes both paths of a kernel. Even pieces are 16-byte aligned, from 16 bytes to more than one
        // unit, and most of them end in a part-full slot of the TMA-load ring. Odd pieces are not aligned and take
        // the byte path.
        std::vector<Piece> mixed;
        for (std::uint64_t i = 0; i < 300; ++i)
        {
            mixed.push_back(i % 2 == 0 ? Piece{i * 40000, i * 40000, 16 * (1 + (i * 37) % 2100)}
                                       : Piece{i * 40000 + 1, i * 40000 + 7, 1000 + i});
        }
        std::uint64_t seed = 1;
        copyAndCheck(receiver, DirectPeerCopyMethod::kAUTO, blocks, seed++, /*expectKernel=*/false);
        copyAndCheck(receiver, DirectPeerCopyMethod::kCOPY_ENGINE, slices, seed++, /*expectKernel=*/false);
        // Every SM kernel that the device can run: the register kernel runs on every device.
        int major = 0;
        ASSERT_EQ(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 0), CUDA_SUCCESS);
        std::vector<CopyKernelKind> kinds{CopyKernelKind::kRegister};
        if (copyKernelKindFor(major) == CopyKernelKind::kTmaRing)
        {
            kinds.push_back(CopyKernelKind::kTmaRing);
        }
        for (CopyKernelKind const kind : kinds)
        {
            SCOPED_TRACE(kind == CopyKernelKind::kTmaRing ? "TMA-load ring kernel" : "register kernel");
            copyAndCheck(receiver, DirectPeerCopyMethod::kAUTO, slices, seed++, /*expectKernel=*/true, kind);
            copyAndCheck(receiver, DirectPeerCopyMethod::kSM_KERNEL, blocks, seed++, /*expectKernel=*/true, kind);
            copyAndCheck(receiver, DirectPeerCopyMethod::kSM_KERNEL, mixed, seed++, /*expectKernel=*/true, kind);
        }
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
    while (ctx->stats().mappedPeers < 1 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
    }
    ASSERT_EQ(ctx->stats().mappedPeers, 1U);
    std::uint64_t const poolBytes = decodeExport(receiver.exportBlob())->regions.at(0).size;
    // The receiver frees its pool, but this process still maps it.
    std::uint64_t const freeWhileMapped = receiver.freeBytes(kFree);
    ctx->onInvalidateRemoteAgent("gen");
    EXPECT_EQ(ctx->stats().mappedPeers, 0U);
    // The worker unmaps the retired mapping; then the device frees the pool.
    std::uint64_t freeAfterUnmap = 0;
    while (freeAfterUnmap < freeWhileMapped + poolBytes * 9 / 10 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
        freeAfterUnmap = receiver.freeBytes(kFreeBytes);
    }
    EXPECT_GE(freeAfterUnmap, freeWhileMapped + poolBytes * 9 / 10);
    EXPECT_TRUE(ctx->stop(5000ms));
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
