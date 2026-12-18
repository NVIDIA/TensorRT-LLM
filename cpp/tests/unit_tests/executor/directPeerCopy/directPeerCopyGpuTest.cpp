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
// two talk over pipes. A test skips only when the device cannot export the handle type, when this process cannot
// export a FABRIC allocation (no IMEX channel), or, across GPUs, when no second GPU has an NVLink path to GPU 0.
// Otherwise every failure to create the transport or to export the pool fails the test.

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/nvmlWrapper.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopy.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/exportBlob.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/fdExchange.h"
#include "vmmPool.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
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
constexpr auto kImportTimeout = 30s;

// Receiver commands.
constexpr char kZero = 'Z';
constexpr char kCheck = 'C';
constexpr char kFree = 'F';
constexpr char kFreeBytes = 'M';
constexpr char kReplace = 'R';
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

std::uint64_t deviceFreeBytes()
{
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    (void) cudaMemGetInfo(&freeBytes, &totalBytes);
    return freeBytes;
}

//! The receiver process: export a VMM pool and answer commands until kExit. It registers the pool from `offset` on.
int runReceiver(char const* spec)
{
    int in = -1;
    int out = -1;
    char type[16] = {};
    std::size_t chunks = 0;
    std::size_t offset = 0;
    if (std::sscanf(spec, "%d,%d,%15[^,],%zu,%zu", &in, &out, type, &chunks, &offset) != 5)
    {
        return 2;
    }
    auto const handleType
        = std::strcmp(type, "fabric") == 0 ? CU_MEM_HANDLE_TYPE_FABRIC : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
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
    DirectPeerCopyConfig config;
    config.enable = true;
    auto gen = DirectPeerCopy::create(config, "gpu-test-gen", 0);
    std::optional<VmmPool> pool;
    auto const region = [&]
    { return RegisterDescs(MemoryType::kVRAM, {MemoryDesc(pool->data() + offset, pool->bytes() - offset, 0)}); };
    //! Allocate a pool, register it and take its export. The export stays empty when a step fails.
    auto const exportNewPool = [&]
    {
        blob.clear();
        try
        {
            pool.emplace(chunks, handleType);
        }
        catch (std::exception const&)
        {
            // A FABRIC pool also needs an IMEX channel.
            return;
        }
        if (gen)
        {
            gen->onRegisterMemory(region());
            blob = gen->localExport();
        }
    };
    exportNewPool();
    if (!reportExport() || blob.empty())
    {
        return 5;
    }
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
                = cudaMemset(pool->data(), 0, pool->bytes()) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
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
            std::vector<std::uint8_t> host(pool->bytes());
            std::uint64_t mismatches = pool->bytes();
            if (cudaMemcpy(host.data(), pool->data(), pool->bytes(), cudaMemcpyDeviceToHost) == cudaSuccess)
            {
                // Each written byte must hold the pattern; then it is cleared, so every other byte must be zero.
                mismatches = 0;
                for (auto const& range : ranges)
                {
                    for (std::uint64_t i = range.offset; i < range.offset + range.bytes; ++i)
                    {
                        mismatches += host[i] != pattern(seed, i) ? 1 : 0;
                        host[i] = 0;
                    }
                }
                for (auto const byte : host)
                {
                    mismatches += byte != 0 ? 1 : 0;
                }
            }
            writeValue(out, mismatches);
        }
        else if (command == kFree || command == kFreeBytes)
        {
            if (command == kFree && pool)
            {
                gen->onDeregisterMemory(region());
                pool.reset();
            }
            writeValue(out, deviceFreeBytes());
        }
        else if (command == kReplace)
        {
            gen->onDeregisterMemory(region());
            pool.reset();
            std::uint64_t const freeWithoutPool = deviceFreeBytes();
            exportNewPool();
            (void) (reportExport() && writeValue(out, freeWithoutPool));
        }
    }
    if (gen)
    {
        (void) gen->stop(5000ms);
    }
    return 0;
}

//! A receiver child process exporting a pool of `chunks` chunks with one handle type. It registers the pool from
//! `offset` on.
class Receiver
{
public:
    explicit Receiver(char const* handleType, std::size_t chunks = kPoolChunks, std::size_t offset = 0)
    {
        int toChild[2];
        int fromChild[2];
        if (::pipe(toChild) != 0 || ::pipe(fromChild) != 0)
        {
            return;
        }
        std::string const spec = std::string(kReceiverEnv) + "=" + std::to_string(toChild[0]) + ","
            + std::to_string(fromChild[1]) + "," + handleType + "," + std::to_string(chunks) + ","
            + std::to_string(offset);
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
        if (spawned)
        {
            (void) readExport();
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

    //! Free the pool and export a new one, which exportBlob() then returns. Returns the device's free bytes between
    //! the two pools.
    [[nodiscard]] std::uint64_t replacePool()
    {
        std::uint64_t bytes = 0;
        (void) (writeValue(mOut, kReplace) && readExport() && readValue(mIn, bytes));
        return bytes;
    }

private:
    bool readExport()
    {
        std::uint64_t length = 0;
        if (!readValue(mIn, length))
        {
            return false;
        }
        mExport.resize(length);
        return readAll(mIn, mExport.data(), length);
    }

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

//! Whether this process can create and export a FABRIC allocation. That needs an IMEX channel, which no device
//! attribute shows.
bool canExportFabric()
{
    try
    {
        VmmPool pool(1, CU_MEM_HANDLE_TYPE_FABRIC);
        CUmemGenericAllocationHandle handle = 0;
        if (cuMemRetainAllocationHandle(&handle, pool.data()) != CUDA_SUCCESS)
        {
            return false;
        }
        CUmemFabricHandle fabric{};
        CUresult const result = cuMemExportToShareableHandle(&fabric, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
        (void) cuMemRelease(handle);
        return result == CUDA_SUCCESS;
    }
    catch (std::exception const&)
    {
        return false;
    }
}

//! Waits until `agent` maps `peers` peers. False after kImportTimeout.
bool waitMappedPeers(DirectPeerCopy const& agent, std::uint32_t peers)
{
    auto const deadline = std::chrono::steady_clock::now() + kImportTimeout;
    while (agent.stats().mappedPeers != peers && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
    }
    return agent.stats().mappedPeers == peers;
}

//! The start of the pool that `blob` exports: chunk 0 of its first region.
std::uint64_t poolBaseOf(std::string const& blob)
{
    auto const exported = decodeExport(blob);
    return exported ? exported->regions.at(0).chunkBase : 0;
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

    //! A copying agent on `device` that maps the regions of `peerExport`. `source` is its registered source buffer of
    //! kSourceBytes; nullptr means mSource on device 0.
    std::unique_ptr<DirectPeerCopy> makeSender(
        DirectPeerCopyConfig config, std::string const& peerExport, int device = 0, void* source = nullptr)
    {
        config.enable = true;
        auto ctx = DirectPeerCopy::create(config, "gpu-test-ctx", device);
        if (ctx)
        {
            ctx->onRegisterMemory(RegisterDescs(MemoryType::kVRAM,
                {MemoryDesc(reinterpret_cast<std::uintptr_t>(source != nullptr ? source : mSource), kSourceBytes,
                    static_cast<std::uint32_t>(device))}));
            ctx->onLoadRemoteAgent("gen", peerExport);
        }
        return ctx;
    }

    //! A copying agent on `device` that maps the pool of `receiver`.
    std::unique_ptr<DirectPeerCopy> makeSender(
        DirectPeerCopyConfig config, Receiver const& receiver, int device = 0, void* source = nullptr)
    {
        return makeSender(config, receiver.exportBlob(), device, source);
    }

    //! Fill the source with the pattern of `seed` for `pieces` and zero the pool of `receiver`. Returns the write, or
    //! std::nullopt when a step fails.
    std::optional<TransferRequest> prepareWrite(
        Receiver& receiver, std::vector<Piece> const& pieces, std::uint64_t seed, void* source = nullptr)
    {
        source = source != nullptr ? source : mSource;
        std::uint64_t const poolBase = poolBaseOf(receiver.exportBlob());
        std::vector<std::uint8_t> host(kSourceBytes, 0);
        std::vector<MemoryDesc> srcs;
        std::vector<MemoryDesc> dsts;
        for (auto const& piece : pieces)
        {
            for (std::uint64_t i = 0; i < piece.bytes; ++i)
            {
                host[piece.src + i] = pattern(seed, piece.dst + i);
            }
            srcs.emplace_back(reinterpret_cast<std::uintptr_t>(source) + piece.src, piece.bytes, 0);
            dsts.emplace_back(poolBase + piece.dst, piece.bytes, 0);
        }
        if (cudaMemcpy(source, host.data(), kSourceBytes, cudaMemcpyHostToDevice) != cudaSuccess || !receiver.zero())
        {
            ADD_FAILURE() << "preparing the write failed";
            return std::nullopt;
        }
        return TransferRequest(
            TransferOp::kWRITE, TransferDescs(MemoryType::kVRAM, srcs), TransferDescs(MemoryType::kVRAM, dsts), "gen");
    }

    //! Prepare the write of `pieces` (see prepareWrite) and submit it. Returns the status, or nullptr when the write
    //! falls back.
    std::unique_ptr<TransferStatus> submit(DirectPeerCopy& ctx, Receiver& receiver, std::vector<Piece> const& pieces,
        std::uint64_t seed, void* source = nullptr)
    {
        auto const request = prepareWrite(receiver, pieces, seed, source);
        return request ? ctx.trySubmit(*request) : nullptr;
    }

    //! Write `pieces` directly; the receiver checks every byte of its pool.
    void writeAndCheck(DirectPeerCopy& ctx, Receiver& receiver, std::vector<Piece> const& pieces, std::uint64_t seed,
        void* source = nullptr)
    {
        auto status = submit(ctx, receiver, pieces, seed, source);
        ASSERT_NE(status, nullptr) << "fallbacks: " << ctx.stats().fallbacks;
        ASSERT_EQ(status->wait(10000), TransferState::kSUCCESS) << status->getLastStatusStr();
        EXPECT_TRUE(status->release());
        EXPECT_FALSE(status->isUnquiesced());
        std::vector<Range> ranges;
        for (auto const& piece : pieces)
        {
            ranges.push_back(Range{piece.dst, piece.bytes});
        }
        EXPECT_EQ(receiver.mismatches(seed, ranges), 0U);
    }

    //! Copy `pieces` with a new agent using `method`; the receiver checks every byte of its pool.
    void copyAndCheck(Receiver& receiver, DirectPeerCopyMethod method, std::vector<Piece> const& pieces,
        std::uint64_t seed, bool expectKernel)
    {
        DirectPeerCopyConfig config;
        config.copyMethod = method;
        auto ctx = makeSender(config, receiver);
        ASSERT_NE(ctx, nullptr);
        ASSERT_TRUE(waitMappedPeers(*ctx, 1)) << "import did not finish";
        writeAndCheck(*ctx, receiver, pieces, seed);
        auto const stats = ctx->stats();
        EXPECT_EQ(stats.smKernelSubmits, expectKernel ? 1U : 0U);
        EXPECT_EQ(stats.copyEngineSubmits, expectKernel ? 0U : 1U);
        EXPECT_TRUE(ctx->stop(5000ms));
    }

    void runCopies(char const* handleType)
    {
        Receiver receiver(handleType);
        ASSERT_FALSE(receiver.exportBlob().empty()) << "the receiver exported no " << handleType << " pool";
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
        // One request mixes both paths of a kernel. Pieces 0, 3, 6, ... are 16-byte aligned and have 16 bytes to more
        // than one unit. Most of them end in a part-full slot of the TMA-load ring kernel. Pieces 1, 4, 7, ... have
        // other offsets from a 16-byte boundary on each side and take the byte path. Pieces 2, 5, 8, ... have the same
        // offset on both sides: a head and a tail take the byte path and the rest takes the vector path.
        std::vector<Piece> mixed;
        for (std::uint64_t i = 0; i < 300; ++i)
        {
            std::uint64_t const at = i * 40000;
            mixed.push_back(i % 3 == 0 ? Piece{at, at, 16 * (1 + (i * 37) % 2100)}
                    : i % 3 == 1       ? Piece{at + 1, at + 7, 1000 + i}
                                       : Piece{at + 5, at + 16 * 7 + 5, 100 + (i * 263) % 39000});
        }
        // An aligned segment with a size that is not a multiple of 16: a full aligned unit, then an unaligned tail.
        mixed.push_back(Piece{300 * 40000, 300 * 40000, 33601});
        // Two units, so one CTA. One warp has only an unaligned unit and one warp has an aligned unit. The other warps
        // have nothing to copy.
        std::vector<Piece> const twoUnits{Piece{1, 7, 1000}, Piece{64 << 10, 64 << 10, 4096 + 48}};
        std::uint64_t seed = 1;
        copyAndCheck(receiver, DirectPeerCopyMethod::kAUTO, slices, seed++, /*expectKernel=*/true);
        copyAndCheck(receiver, DirectPeerCopyMethod::kAUTO, blocks, seed++, /*expectKernel=*/false);
        // Forced methods, each on the other's pattern.
        copyAndCheck(receiver, DirectPeerCopyMethod::kCOPY_ENGINE, slices, seed++, /*expectKernel=*/false);
        copyAndCheck(receiver, DirectPeerCopyMethod::kSM_KERNEL, blocks, seed++, /*expectKernel=*/true);
        copyAndCheck(receiver, DirectPeerCopyMethod::kSM_KERNEL, mixed, seed++, /*expectKernel=*/true);
        copyAndCheck(receiver, DirectPeerCopyMethod::kSM_KERNEL, twoUnits, seed++, /*expectKernel=*/true);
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
    if (!canExportFabric())
    {
        GTEST_SKIP() << "this process cannot export a FABRIC allocation: no IMEX channel";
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
    auto ctx = makeSender({}, receiver);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    std::uint64_t const poolBytes = decodeExport(receiver.exportBlob())->regions.at(0).size;
    // The receiver frees its pool, but this process still maps it.
    std::uint64_t const freeWhileMapped = receiver.freeBytes(kFree);
    ctx->onInvalidateRemoteAgent("gen");
    EXPECT_EQ(ctx->stats().mappedPeers, 0U);
    // The worker unmaps the retired mapping; then the device frees the pool.
    auto const deadline = std::chrono::steady_clock::now() + kImportTimeout;
    std::uint64_t freeAfterUnmap = 0;
    while (freeAfterUnmap < freeWhileMapped + poolBytes * 9 / 10 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
        freeAfterUnmap = receiver.freeBytes(kFreeBytes);
    }
    EXPECT_GE(freeAfterUnmap, freeWhileMapped + poolBytes * 9 / 10);
    EXPECT_TRUE(ctx->stop(5000ms));
}

// A changed export retires the old mapping and maps the new pool, which then gets the writes.
TEST_F(DirectPeerCopyGpuTest, AReloadWithANewPoolMapsTheNewPool)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export POSIX_FD handles";
    }
    Receiver receiver("posix_fd");
    ASSERT_FALSE(receiver.exportBlob().empty());
    auto ctx = makeSender({}, receiver);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    std::uint64_t const poolBytes = decodeExport(receiver.exportBlob())->regions.at(0).size;
    std::uint64_t const freeWithoutPool = receiver.replacePool();
    ASSERT_FALSE(receiver.exportBlob().empty());
    ctx->onLoadRemoteAgent("gen", receiver.exportBlob());
    // Without the old mapping, the device frees the old pool.
    auto const deadline = std::chrono::steady_clock::now() + kImportTimeout;
    while (receiver.freeBytes(kFreeBytes) + poolBytes / 10 < freeWithoutPool
        && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
    }
    EXPECT_GE(receiver.freeBytes(kFreeBytes) + poolBytes / 10, freeWithoutPool);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    writeAndCheck(*ctx, receiver, {Piece{0, 4096, 1 << 20}}, /*seed=*/11);
    EXPECT_TRUE(ctx->stop(5000ms));
}

// After the idle timeout, the mapping goes. The next write falls back and maps the peer again, and later writes go
// direct. After the next idle timeout, the receiver frees its pool, and then the device frees the pool.
TEST_F(DirectPeerCopyGpuTest, AnIdlePeerIsUnmappedAndMappedAgain)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export POSIX_FD handles";
    }
    Receiver receiver("posix_fd");
    ASSERT_FALSE(receiver.exportBlob().empty());
    std::uint64_t const poolBytes = decodeExport(receiver.exportBlob())->regions.at(0).size;
    DirectPeerCopyConfig config;
    config.idleUnmapTimeoutS = 0.5;
    auto ctx = makeSender(config, receiver);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    ASSERT_TRUE(waitMappedPeers(*ctx, 0)) << "the idle peer stays mapped";
    std::vector<Piece> const pieces{Piece{0, 4096, 64 << 10}};
    EXPECT_EQ(submit(*ctx, receiver, pieces, /*seed=*/12), nullptr);
    EXPECT_EQ(ctx->stats().fallbacks, 1U);
    // On a slow host, the peer can go idle again before the write. Then the write falls back and maps the peer again.
    std::unique_ptr<TransferStatus> status;
    auto const deadline = std::chrono::steady_clock::now() + kImportTimeout;
    while (status == nullptr && std::chrono::steady_clock::now() < deadline)
    {
        ASSERT_TRUE(waitMappedPeers(*ctx, 1));
        status = submit(*ctx, receiver, pieces, /*seed=*/13);
    }
    ASSERT_NE(status, nullptr);
    ASSERT_EQ(status->wait(10000), TransferState::kSUCCESS) << status->getLastStatusStr();
    EXPECT_EQ(receiver.mismatches(13, {Range{4096, 64 << 10}}), 0U);

    ASSERT_TRUE(waitMappedPeers(*ctx, 0)) << "the idle peer stays mapped";
    std::uint64_t const freeWithPool = receiver.freeBytes(kFreeBytes);
    std::uint64_t freeWithoutPool = receiver.freeBytes(kFree);
    auto const freeDeadline = std::chrono::steady_clock::now() + kImportTimeout;
    while (freeWithoutPool < freeWithPool + poolBytes * 9 / 10 && std::chrono::steady_clock::now() < freeDeadline)
    {
        std::this_thread::sleep_for(5ms);
        freeWithoutPool = receiver.freeBytes(kFreeBytes);
    }
    EXPECT_GE(freeWithoutPool, freeWithPool + poolBytes * 9 / 10) << "this process still maps the pool";
    EXPECT_TRUE(ctx->stop(5000ms));
}

// A region of the export that does not map is left out. After a failed fetch, the import fetches no later POSIX_FD
// region. Writes to the regions that it leaves out fall back, and writes to the other regions of the peer go direct.
TEST_F(DirectPeerCopyGpuTest, ARegionThatDoesNotMapIsLeftOut)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export POSIX_FD handles";
    }
    Receiver receiver("posix_fd");
    ASSERT_FALSE(receiver.exportBlob().empty());
    // The registered region becomes the first half of the pool. The second half becomes a region that the receiver
    // did not register, so its handle server refuses to export the handles. The whole registered region comes last.
    // Its fetch would succeed, but the import does not try it.
    auto exported = decodeExport(receiver.exportBlob());
    ASSERT_TRUE(exported.has_value());
    ExportedRegion& registered = exported->regions.at(0);
    ExportedRegion const whole = registered;
    ExportedRegion unregistered = registered;
    std::uint32_t const half = registered.chunkCount / 2;
    std::uint64_t const halfBytes = std::uint64_t{half} * registered.chunkSize;
    registered.size = halfBytes;
    registered.chunkCount = half;
    unregistered.base += halfBytes;
    unregistered.chunkBase += halfBytes;
    unregistered.size -= halfBytes;
    unregistered.chunkCount -= half;
    unregistered.epoch += 1000;
    exported->regions.push_back(unregistered);
    exported->regions.push_back(whole);

    auto ctx = makeSender({}, encodeExport(*exported));
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1)) << "the region that maps does not make the peer ready";
    writeAndCheck(*ctx, receiver, {Piece{0, 4096, 64 << 10}}, /*seed=*/19);
    EXPECT_EQ(ctx->stats().smKernelSubmits + ctx->stats().copyEngineSubmits, 1U);
    EXPECT_EQ(submit(*ctx, receiver, {Piece{0, halfBytes + 4096, 64 << 10}}, /*seed=*/20), nullptr);
    EXPECT_EQ(ctx->stats().fallbacks, 1U);
    EXPECT_EQ(ctx->stats().mappedPeers, 1U);
    EXPECT_TRUE(ctx->stop(5000ms));
}

// The receiver registers its pool from 4 KiB into the first chunk on. Writes go to the right bytes, and a write before
// the region falls back.
TEST_F(DirectPeerCopyGpuTest, ARegionThatStartsInsideAChunkIsByteExact)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export POSIX_FD handles";
    }
    constexpr std::uint64_t kOffset = 4096;
    Receiver receiver("posix_fd", kPoolChunks, kOffset);
    ASSERT_FALSE(receiver.exportBlob().empty());
    auto const exported = decodeExport(receiver.exportBlob());
    ASSERT_TRUE(exported.has_value());
    ASSERT_EQ(exported->regions.at(0).base, exported->regions.at(0).chunkBase + kOffset);
    std::uint64_t const chunk = exported->regions.at(0).chunkSize;
    std::uint64_t const poolEnd = kOffset + exported->regions.at(0).size;
    auto ctx = makeSender({}, receiver);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    writeAndCheck(*ctx, receiver,
        {Piece{0, kOffset, 4096}, Piece{8192, chunk - 100, 200}, Piece{16384, poolEnd - 4096, 4096}}, /*seed=*/14);
    EXPECT_EQ(submit(*ctx, receiver, {Piece{0, 0, 4096}}, /*seed=*/15), nullptr);
    EXPECT_TRUE(ctx->stop(5000ms));
}

// One fetch carries at most kMaxFdsPerFetch file descriptors, so a larger pool takes several fetches.
TEST_F(DirectPeerCopyGpuTest, APoolOfManyChunksMapsEveryChunk)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export POSIX_FD handles";
    }
    Receiver receiver("posix_fd", kMaxFdsPerFetch + 1);
    ASSERT_FALSE(receiver.exportBlob().empty());
    std::uint64_t const chunk = decodeExport(receiver.exportBlob())->regions.at(0).chunkSize;
    auto ctx = makeSender({}, receiver);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    std::uint64_t const lastChunk = kMaxFdsPerFetch * chunk;
    writeAndCheck(*ctx, receiver,
        {Piece{0, 4096, 4096}, Piece{8192, lastChunk - 2048, 4096}, Piece{16384, lastChunk + 8192, 4096}},
        /*seed=*/16);
    EXPECT_TRUE(ctx->stop(5000ms));
}

// One cuMemcpyBatchAsync call takes at most 8,192 copies, so this request takes two calls.
TEST_F(DirectPeerCopyGpuTest, TheCopyEngineCopiesMoreSegmentsThanOneBatchHolds)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export POSIX_FD handles";
    }
    Receiver receiver("posix_fd");
    ASSERT_FALSE(receiver.exportBlob().empty());
    DirectPeerCopyConfig config;
    config.copyMethod = DirectPeerCopyMethod::kCOPY_ENGINE;
    auto ctx = makeSender(config, receiver);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    // The destinations have gaps, so no segments merge.
    std::vector<Piece> pieces;
    for (std::uint64_t i = 0; i < 8192 + 100; ++i)
    {
        pieces.push_back(Piece{i * 64, i * 128, 64});
    }
    writeAndCheck(*ctx, receiver, pieces, /*seed=*/17);
    EXPECT_EQ(ctx->stats().copyEngineSubmits, 1U);
    EXPECT_TRUE(ctx->stop(5000ms));
}

// A CUDA graph capture in global mode on another thread refuses some driver calls of this thread, and each refusal
// invalidates the capture. The capture stays valid while this thread writes with the SM kernel, waits for the write,
// stops the agent and destroys the agent and the status.
TEST_F(DirectPeerCopyGpuTest, AGraphCaptureOnAnotherThreadStaysValid)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export POSIX_FD handles";
    }
    Receiver receiver("posix_fd");
    ASSERT_FALSE(receiver.exportBlob().empty());
    DirectPeerCopyConfig config;
    config.copyMethod = DirectPeerCopyMethod::kSM_KERNEL;
    auto ctx = makeSender(config, receiver);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    // The capture also refuses the synchronous copy of the preparation, so the preparation comes first.
    auto const request = prepareWrite(receiver, {Piece{0, 4096, 64 << 10}}, /*seed=*/21);
    ASSERT_TRUE(request.has_value());

    std::promise<cudaError_t> captureBegun;
    std::promise<void> agentDestroyed;
    auto captureBegunResult = captureBegun.get_future();
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    cudaError_t captureEnd = cudaErrorUnknown;
    std::thread capturer(
        [&, destroyed = agentDestroyed.get_future()]
        {
            cudaStream_t stream = nullptr;
            cudaError_t result = cudaSetDevice(0);
            result = result == cudaSuccess ? cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) : result;
            result = result == cudaSuccess ? cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) : result;
            captureBegun.set_value(result);
            destroyed.wait();
            if (result == cudaSuccess)
            {
                (void) cudaStreamIsCapturing(stream, &captureStatus);
                cudaGraph_t graph = nullptr;
                captureEnd = cudaStreamEndCapture(stream, &graph);
                if (graph != nullptr)
                {
                    (void) cudaGraphDestroy(graph);
                }
            }
            if (stream != nullptr)
            {
                (void) cudaStreamDestroy(stream);
            }
        });
    bool const captureBegan = captureBegunResult.get() == cudaSuccess;
    bool submitted = false;
    TransferState state = TransferState::kIN_PROGRESS;
    std::string statusText;
    bool stopped = false;
    if (captureBegan)
    {
        auto status = ctx->trySubmit(*request);
        submitted = status != nullptr;
        state = submitted ? status->wait(10000) : state;
        statusText = submitted ? status->getLastStatusStr() : "";
        stopped = ctx->stop(5000ms);
        ctx.reset();
    }
    agentDestroyed.set_value();
    capturer.join();

    ASSERT_TRUE(captureBegan);
    EXPECT_EQ(captureStatus, cudaStreamCaptureStatusActive);
    EXPECT_EQ(captureEnd, cudaSuccess) << cudaGetErrorName(captureEnd);
    ASSERT_TRUE(submitted);
    EXPECT_EQ(state, TransferState::kSUCCESS) << statusText;
    EXPECT_TRUE(stopped);
    EXPECT_EQ(receiver.mismatches(21, {Range{4096, 64 << 10}}), 0U);
}

// The copying agent runs on GPU 1 and the receiver on GPU 0, when the GPUs have an NVLink path.
TEST_F(DirectPeerCopyGpuTest, PosixFdCopiesAcrossGpus)
{
    if (!exportsHandles(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED))
    {
        GTEST_SKIP() << "this device cannot export POSIX_FD handles";
    }
    int devices = 0;
    ASSERT_EQ(cudaGetDeviceCount(&devices), cudaSuccess);
    if (devices < 2)
    {
        GTEST_SKIP() << "only one GPU";
    }
    std::array<std::array<char, 32>, 2> busIds{};
    for (int device = 0; device < 2; ++device)
    {
        ASSERT_EQ(
            cudaDeviceGetPCIBusId(busIds[device].data(), static_cast<int>(busIds[device].size()), device), cudaSuccess);
    }
    tensorrt_llm::common::NvmlManager nvml;
    std::array<nvmlDevice_t, 2> handles{};
    nvmlGpuP2PStatus_t status = NVML_P2P_STATUS_UNKNOWN;
    for (int device = 0; device < 2; ++device)
    {
        ASSERT_EQ(nvml.wrapper().nvmlDeviceGetHandleByPciBusId(busIds[device].data(), &handles[device]), NVML_SUCCESS);
    }
    ASSERT_EQ(nvml.wrapper().nvmlDeviceGetP2PStatus(handles[1], handles[0], NVML_P2P_CAPS_INDEX_NVLINK, &status),
        NVML_SUCCESS);
    if (status != NVML_P2P_STATUS_OK)
    {
        GTEST_SKIP() << "GPU 0 and GPU 1 have no NVLink path";
    }
    Receiver receiver("posix_fd");
    ASSERT_FALSE(receiver.exportBlob().empty());
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    void* source = nullptr;
    ASSERT_EQ(cudaMalloc(&source, kSourceBytes), cudaSuccess);
    {
        auto ctx = makeSender({}, receiver, /*device=*/1, source);
        ASSERT_NE(ctx, nullptr);
        EXPECT_TRUE(waitMappedPeers(*ctx, 1));
        writeAndCheck(*ctx, receiver, {Piece{0, 4096, 1 << 20}, Piece{2 << 20, 8 << 20, 8 << 10}}, /*seed=*/18, source);
        EXPECT_TRUE(ctx->stop(5000ms));
    }
    (void) cudaFree(source);
    (void) cudaSetDevice(0);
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
