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

// Two agents on GPU 0 in this process: the exporting agent ("gen") exports a VMM pool, and the copying agent ("ctx")
// maps the pool and writes it. After each write, the test checks every byte of the pool. A test skips only when the
// device cannot export the handle type, or when this process cannot export a FABRIC allocation (no IMEX channel).
// Otherwise every failure to create an agent or to export the pool fails the test.

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopy.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/fdExchange.h"
#include "vmmPool.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using namespace tensorrt_llm::executor::kv_cache;
using namespace tensorrt_llm::executor::kv_cache::direct;
using tensorrt_llm::executor::kv_cache::direct::test::VmmPool;

namespace
{

constexpr std::size_t kPoolChunks = 64;
constexpr auto kImportTimeout = 30s;

//! The byte expected at pool offset `offset` after a write tagged `seed`.
std::uint8_t pattern(std::uint64_t seed, std::uint64_t offset)
{
    std::uint64_t x = offset * 0x9E3779B97F4A7C15ULL + seed;
    x ^= x >> 29;
    return static_cast<std::uint8_t>(x | 1U);
}

//! One copy: (source offset, destination offset in the pool, bytes).
struct Piece
{
    std::uint64_t src;
    std::uint64_t dst;
    std::uint64_t bytes;
};

std::uint64_t deviceFreeBytes()
{
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    (void) cudaMemGetInfo(&freeBytes, &totalBytes);
    return freeBytes;
}

//! Waits until the device has at least `bytes` free memory. Returns the free memory.
std::uint64_t waitFreeBytes(std::uint64_t bytes)
{
    auto const deadline = std::chrono::steady_clock::now() + kImportTimeout;
    std::uint64_t freeBytes = deviceFreeBytes();
    while (freeBytes < bytes && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
        freeBytes = deviceFreeBytes();
    }
    return freeBytes;
}

//! The exporting agent and its pool of `chunks` chunks with one handle type. It registers the pool from `offset` on.
class Exporter
{
public:
    explicit Exporter(CUmemAllocationHandleType handleType, std::size_t chunks = kPoolChunks, std::uint64_t offset = 0)
        : mHandleType{handleType}
        , mChunks{chunks}
        , mOffset{offset}
    {
        DirectPeerCopyConfig config;
        config.enable = true;
        mTransport = DirectPeerCopy::create(config, "gpu-test-gen", 0);
        exportNewPool();
    }

    //! The export of the pool. Empty when the pool or its export failed.
    [[nodiscard]] std::string const& exportBlob() const
    {
        return mExport;
    }

    [[nodiscard]] char* pool() const
    {
        return mPool->data();
    }

    [[nodiscard]] std::uint64_t poolBytes() const
    {
        return mPool->bytes();
    }

    //! Deregister and free the pool. A peer that maps the pool keeps its memory.
    void freePool()
    {
        mTransport->onDeregisterMemory(region());
        mPool.reset();
    }

    //! Free the pool and export a new one. Returns the free memory of the device between the two pools.
    [[nodiscard]] std::uint64_t replacePool()
    {
        freePool();
        std::uint64_t const freeWithoutPool = deviceFreeBytes();
        exportNewPool();
        return freeWithoutPool;
    }

    //! The bytes of the pool that do not hold the pattern of `seed` in `pieces`, or zero elsewhere.
    [[nodiscard]] std::uint64_t mismatches(std::uint64_t seed, std::vector<Piece> const& pieces) const
    {
        std::vector<std::uint8_t> host(poolBytes());
        if (cudaMemcpy(host.data(), pool(), host.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
        {
            return host.size();
        }
        std::uint64_t mismatches = 0;
        for (auto const& piece : pieces)
        {
            for (std::uint64_t i = piece.dst; i < piece.dst + piece.bytes; ++i)
            {
                mismatches += host[i] != pattern(seed, i) ? 1 : 0;
                host[i] = 0;
            }
        }
        for (auto const byte : host)
        {
            mismatches += byte != 0 ? 1 : 0;
        }
        return mismatches;
    }

private:
    [[nodiscard]] RegisterDescs region() const
    {
        return RegisterDescs(MemoryType::kVRAM, {MemoryDesc(pool() + mOffset, poolBytes() - mOffset, 0)});
    }

    void exportNewPool()
    {
        mExport.clear();
        try
        {
            mPool.emplace(mChunks, mHandleType);
        }
        catch (std::exception const&)
        {
            // A FABRIC pool also needs an IMEX channel.
            return;
        }
        if (mTransport)
        {
            mTransport->onRegisterMemory(region());
            mExport = mTransport->localExport();
        }
    }

    CUmemAllocationHandleType const mHandleType;
    std::size_t const mChunks;
    std::uint64_t const mOffset;
    std::optional<VmmPool> mPool;
    //! Destroyed before the pool, so its handle server stops first.
    std::unique_ptr<DirectPeerCopy> mTransport;
    std::string mExport;
};

//! Create a FABRIC allocation on device 0 and export its handle. Returns CUDA_SUCCESS or the result of the first call
//! that fails. A FABRIC allocation needs an IMEX channel, which no device attribute shows. Without one, the driver
//! refuses the allocation or the export with CUDA_ERROR_NOT_PERMITTED or CUDA_ERROR_NOT_SUPPORTED.
CUresult exportFabricAllocation()
{
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
    std::size_t chunk = 0;
    CUmemGenericAllocationHandle handle = 0;
    CUresult result = cuMemGetAllocationGranularity(&chunk, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    result = result == CUDA_SUCCESS ? cuMemCreate(&handle, chunk, &prop, 0) : result;
    if (result != CUDA_SUCCESS)
    {
        return result;
    }
    CUmemFabricHandle fabric{};
    result = cuMemExportToShareableHandle(&fabric, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
    (void) cuMemRelease(handle);
    return result;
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

//! A kernel that adds 1 to the 32-bit counter at `running` in each block, then spins until the 32-bit flag at `flag` is
//! not zero. The counter is in host memory, so the add has system scope.
constexpr char kSpinPtx[] = R"(
.version 6.0
.target sm_60
.address_size 64

.visible .entry spinUntilReleased(.param .u64 flag, .param .u64 running)
{
    .reg .pred %p<2>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd0, [flag];
    ld.param.u64 %rd2, [running];
    cvta.to.global.u64 %rd1, %rd0;
    cvta.to.global.u64 %rd3, %rd2;
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra WAIT;
    red.sys.global.add.u32 [%rd3], 1;
WAIT:
    ld.volatile.global.u32 %r0, [%rd1];
    setp.eq.u32 %p0, %r0, 0;
    @%p0 bra WAIT;
    ret;
}
)";

//! Fills every thread slot of GPU 0 with a kernel that spins until release(). Meanwhile no other kernel of this
//! process starts on the GPU. The copy engines still run.
class GpuStall
{
public:
    //! Returns after every block of the kernel runs, or after kStartTimeout.
    GpuStall()
    {
        constexpr unsigned kThreads = 256;
        constexpr auto kStartTimeout = 10s;
        int multiprocessors = 0;
        int blocksPerMultiprocessor = 0;
        void* running = nullptr;
        bool const ready = cuModuleLoadData(&mModule, kSpinPtx) == CUDA_SUCCESS
            && cuModuleGetFunction(&mKernel, mModule, "spinUntilReleased") == CUDA_SUCCESS
            && cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerMultiprocessor, mKernel, kThreads, 0)
                == CUDA_SUCCESS
            && cuDeviceGetAttribute(&multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0) == CUDA_SUCCESS
            && cudaMalloc(&mFlag, sizeof(std::uint32_t)) == cudaSuccess
            && cudaMemset(mFlag, 0, sizeof(std::uint32_t)) == cudaSuccess
            && cudaHostAlloc(&mRunning, sizeof(std::uint32_t), cudaHostAllocMapped) == cudaSuccess
            && cudaHostGetDevicePointer(&running, mRunning, 0) == cudaSuccess
            && cudaStreamCreateWithFlags(&mSpinStream, cudaStreamNonBlocking) == cudaSuccess
            && cudaStreamCreateWithFlags(&mReleaseStream, cudaStreamNonBlocking) == cudaSuccess;
        auto const blocks = static_cast<std::uint32_t>(blocksPerMultiprocessor * multiprocessors);
        auto flag = reinterpret_cast<CUdeviceptr>(mFlag);
        auto counter = reinterpret_cast<CUdeviceptr>(running);
        void* args[] = {&flag, &counter};
        if (ready)
        {
            runningBlocks().store(0);
            mLaunched
                = cuLaunchKernel(mKernel, blocks, 1, 1, kThreads, 1, 1, 0, mSpinStream, args, nullptr) == CUDA_SUCCESS;
        }
        // A launch only queues the blocks. Each block counts itself when it runs.
        auto const deadline = std::chrono::steady_clock::now() + kStartTimeout;
        while (mLaunched && runningBlocks().load() < blocks && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(1ms);
        }
        mStarted = mLaunched && runningBlocks().load() == blocks;
    }

    ~GpuStall()
    {
        release();
        if (mSpinStream != nullptr)
        {
            (void) cudaStreamSynchronize(mSpinStream);
            (void) cudaStreamDestroy(mSpinStream);
        }
        if (mReleaseStream != nullptr)
        {
            (void) cudaStreamDestroy(mReleaseStream);
        }
        if (mRunning != nullptr)
        {
            (void) cudaFreeHost(mRunning);
        }
        if (mFlag != nullptr)
        {
            (void) cudaFree(mFlag);
        }
        if (mModule != nullptr)
        {
            (void) cuModuleUnload(mModule);
        }
    }

    GpuStall(GpuStall const&) = delete;
    GpuStall& operator=(GpuStall const&) = delete;

    //! Whether every block of the kernel runs.
    [[nodiscard]] bool started() const
    {
        return mStarted;
    }

    //! Set the flag with the copy engine. Thread-safe.
    void release()
    {
        if (mLaunched && !mReleased.exchange(true))
        {
            std::uint32_t const one = 1;
            (void) cudaMemcpyAsync(mFlag, &one, sizeof(one), cudaMemcpyHostToDevice, mReleaseStream);
            (void) cudaStreamSynchronize(mReleaseStream);
        }
    }

private:
    [[nodiscard]] std::atomic_ref<std::uint32_t> runningBlocks() const
    {
        return std::atomic_ref<std::uint32_t>(*static_cast<std::uint32_t*>(mRunning));
    }

    CUmodule mModule{nullptr};
    CUfunction mKernel{nullptr};
    void* mFlag{nullptr};
    //! Host memory that the kernel can write: the count of its blocks that run.
    void* mRunning{nullptr};
    cudaStream_t mSpinStream{nullptr};
    cudaStream_t mReleaseStream{nullptr};
    bool mLaunched{false};
    bool mStarted{false};
    std::atomic<bool> mReleased{false};
};

class DirectPeerCopyGpuTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        int devices = 0;
        int posixFd = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        {
            GTEST_SKIP() << "no GPU";
        }
        if (cuDeviceGetAttribute(&posixFd, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, 0)
                != CUDA_SUCCESS
            || posixFd == 0)
        {
            GTEST_SKIP() << "this device cannot export POSIX_FD handles";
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

    //! A copying agent that registers the source buffer and starts to map the pool of `gen`.
    std::unique_ptr<DirectPeerCopy> makeSender(DirectPeerCopyConfig config, Exporter const& gen)
    {
        config.enable = true;
        auto ctx = DirectPeerCopy::create(config, "gpu-test-ctx", 0);
        if (ctx)
        {
            ctx->onRegisterMemory(RegisterDescs(
                MemoryType::kVRAM, {MemoryDesc(reinterpret_cast<std::uintptr_t>(mSource), kSourceBytes, 0)}));
            ctx->onLoadRemoteAgent("gen", gen.exportBlob());
        }
        return ctx;
    }

    //! Fill the source with the pattern of `seed` for `pieces` and zero the pool. Returns the write, or std::nullopt
    //! when a step fails.
    std::optional<TransferRequest> prepareWrite(Exporter& gen, std::vector<Piece> const& pieces, std::uint64_t seed)
    {
        std::vector<std::uint8_t> host(kSourceBytes, 0);
        std::vector<MemoryDesc> srcs;
        std::vector<MemoryDesc> dsts;
        for (auto const& piece : pieces)
        {
            for (std::uint64_t i = 0; i < piece.bytes; ++i)
            {
                host[piece.src + i] = pattern(seed, piece.dst + i);
            }
            srcs.emplace_back(reinterpret_cast<std::uintptr_t>(mSource) + piece.src, piece.bytes, 0);
            dsts.emplace_back(reinterpret_cast<std::uintptr_t>(gen.pool()) + piece.dst, piece.bytes, 0);
        }
        if (cudaMemcpy(mSource, host.data(), kSourceBytes, cudaMemcpyHostToDevice) != cudaSuccess
            || cudaMemset(gen.pool(), 0, gen.poolBytes()) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
        {
            ADD_FAILURE() << "preparing the write failed";
            return std::nullopt;
        }
        return TransferRequest(
            TransferOp::kWRITE, TransferDescs(MemoryType::kVRAM, srcs), TransferDescs(MemoryType::kVRAM, dsts), "gen");
    }

    //! Prepare the write of `pieces` (see prepareWrite) and submit it. Returns the status, or nullptr when the write
    //! falls back.
    std::unique_ptr<TransferStatus> submit(
        DirectPeerCopy& ctx, Exporter& gen, std::vector<Piece> const& pieces, std::uint64_t seed)
    {
        auto const request = prepareWrite(gen, pieces, seed);
        return request ? ctx.trySubmit(*request) : nullptr;
    }

    //! Write `pieces` directly, then check every byte of the pool.
    void writeAndCheck(DirectPeerCopy& ctx, Exporter& gen, std::vector<Piece> const& pieces, std::uint64_t seed)
    {
        auto status = submit(ctx, gen, pieces, seed);
        ASSERT_NE(status, nullptr) << "fallbacks: " << ctx.stats().fallbacks;
        ASSERT_EQ(status->wait(10000), TransferState::kSUCCESS) << status->getLastStatusStr();
        EXPECT_TRUE(status->release());
        EXPECT_FALSE(status->isUnquiesced());
        EXPECT_EQ(gen.mismatches(seed, pieces), 0U);
    }

    //! Write with both copy methods into a pool that exports `handleType` handles. The exporter registers the pool from
    //! kRegionOffset into its first chunk on, so each write also checks the address of a destination in its chunk.
    void runCopies(CUmemAllocationHandleType handleType)
    {
        Exporter gen(handleType, kPoolChunks, kRegionOffset);
        ASSERT_FALSE(gen.exportBlob().empty()) << "the pool has no export";
        // 8 KiB slices: sources packed, destinations every 24 KiB, across chunk boundaries. The plan is larger than
        // 64 KiB. Above that size, the upload call can wait for the earlier work of the upload stream.
        constexpr std::uint64_t kSlices = (64 << 10) / sizeof(CopyUnit) + 1;
        std::vector<Piece> slices;
        for (std::uint64_t i = 0; i < kSlices; ++i)
        {
            slices.push_back(Piece{i * (8 << 10), kRegionOffset + i * (24 << 10), 8 << 10});
        }
        // Both paths of a kernel in one request. Even pieces are 16-byte aligned, and some fill more than one unit.
        // Most of them end in a part-full slot of the TMA-load ring kernel. Odd pieces are not aligned and take the
        // byte path. The last piece is a full aligned unit, then an unaligned tail.
        std::vector<Piece> mixed;
        for (std::uint64_t i = 0; i < 300; ++i)
        {
            std::uint64_t const at = i * 40000;
            mixed.push_back(i % 2 == 0 ? Piece{at, kRegionOffset + at, 16 * (1 + (i * 37) % 2100)}
                                       : Piece{at + 1, kRegionOffset + at + 7, 1000 + i});
        }
        mixed.push_back(Piece{300 * 40000, kRegionOffset + 300 * 40000, 33601});
        // Two units, so one CTA. One warp has an unaligned unit, one warp has an aligned unit, and the other warps
        // have nothing to copy.
        std::vector<Piece> const twoUnits{Piece{1, kRegionOffset + 7, 1000}, Piece{64 << 10, 64 << 10, 4096 + 48}};
        // 1 MiB blocks at scattered destinations. The last block ends at the end of the region.
        std::vector<Piece> blocks;
        for (std::uint64_t i = 0; i < 24; ++i)
        {
            blocks.push_back(Piece{i << 20, kRegionOffset + (((i * 37) % 120) << 20), 1 << 20});
        }
        blocks.push_back(Piece{24 << 20, gen.poolBytes() - (1 << 20), 1 << 20});

        auto ctx = makeSender({}, gen);
        ASSERT_NE(ctx, nullptr);
        ASSERT_TRUE(waitMappedPeers(*ctx, 1));
        std::uint64_t seed = 1;
        writeAndCheck(*ctx, gen, slices, seed++);
        writeAndCheck(*ctx, gen, mixed, seed++);
        writeAndCheck(*ctx, gen, twoUnits, seed++);
        EXPECT_EQ(ctx->stats().smKernelSubmits, 3U) << "auto takes the SM kernel for small copies";
        writeAndCheck(*ctx, gen, blocks, seed++);
        EXPECT_EQ(ctx->stats().copyEngineSubmits, 1U) << "auto takes the copy engine for large copies";
        EXPECT_EQ(submit(*ctx, gen, {Piece{0, 0, 4096}}, seed++), nullptr) << "a write before the region";
        EXPECT_TRUE(ctx->stop(5000ms));

        // One cuMemcpyBatchAsync call takes at most 8,192 copies, so this request takes two calls. The destinations
        // have gaps, so no copies merge.
        DirectPeerCopyConfig config;
        config.copyMethod = DirectPeerCopyMethod::kCOPY_ENGINE;
        ctx = makeSender(config, gen);
        ASSERT_NE(ctx, nullptr);
        ASSERT_TRUE(waitMappedPeers(*ctx, 1));
        std::vector<Piece> segments;
        for (std::uint64_t i = 0; i < 8192 + 100; ++i)
        {
            segments.push_back(Piece{i * 64, kRegionOffset + i * 128, 64});
        }
        writeAndCheck(*ctx, gen, segments, seed++);
        EXPECT_EQ(ctx->stats().copyEngineSubmits, 1U);
        EXPECT_TRUE(ctx->stop(5000ms));
    }

    static constexpr std::uint64_t kRegionOffset = 4096;
    static constexpr std::size_t kSourceBytes = 64ULL << 20;
    void* mSource{nullptr};
};

} // namespace

TEST_F(DirectPeerCopyGpuTest, PosixFdCopiesAreByteExact)
{
    runCopies(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
}

TEST_F(DirectPeerCopyGpuTest, FabricCopiesAreByteExact)
{
    int fabric = 0;
    ASSERT_EQ(cuDeviceGetAttribute(&fabric, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, 0), CUDA_SUCCESS);
    if (fabric == 0)
    {
        GTEST_SKIP() << "this device cannot export FABRIC handles";
    }
    CUresult const exported = exportFabricAllocation();
    char const* name = nullptr;
    std::string const error = cuGetErrorName(exported, &name) == CUDA_SUCCESS ? name : std::to_string(exported);
    if (exported == CUDA_ERROR_NOT_PERMITTED || exported == CUDA_ERROR_NOT_SUPPORTED)
    {
        GTEST_SKIP() << "this process cannot export a FABRIC allocation, so it has no IMEX channel: " << error;
    }
    ASSERT_EQ(exported, CUDA_SUCCESS) << "creating and exporting a FABRIC allocation failed: " << error;
    runCopies(CU_MEM_HANDLE_TYPE_FABRIC);
}

// A changed export and onInvalidateRemoteAgent each retire the mapping. Then the worker unmaps it, and the device
// frees the pool that the exporter freed.
TEST_F(DirectPeerCopyGpuTest, RetiringTheMappingReleasesTheReceiverMemory)
{
    Exporter gen(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    ASSERT_FALSE(gen.exportBlob().empty());
    auto ctx = makeSender({}, gen);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    std::uint64_t const poolBytes = gen.poolBytes();

    // The exporter frees its pool and exports a new one. The new export retires the mapping of the old pool, and the
    // new pool gets the writes.
    std::uint64_t const freeWithoutPool = gen.replacePool();
    ASSERT_FALSE(gen.exportBlob().empty());
    ctx->onLoadRemoteAgent("gen", gen.exportBlob());
    EXPECT_GE(waitFreeBytes(freeWithoutPool - poolBytes / 10), freeWithoutPool - poolBytes / 10);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    writeAndCheck(*ctx, gen, {Piece{0, 4096, 1 << 20}}, /*seed=*/11);

    gen.freePool();
    std::uint64_t const freeWhileMapped = deviceFreeBytes();
    ctx->onInvalidateRemoteAgent("gen");
    EXPECT_EQ(ctx->stats().mappedPeers, 0U);
    EXPECT_GE(waitFreeBytes(freeWhileMapped + poolBytes * 9 / 10), freeWhileMapped + poolBytes * 9 / 10);
    EXPECT_TRUE(ctx->stop(5000ms));
}

// After the idle timeout, the mapping goes. The next write falls back and maps the peer again, and later writes go
// direct.
TEST_F(DirectPeerCopyGpuTest, AnIdlePeerIsUnmappedAndMappedAgain)
{
    Exporter gen(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    ASSERT_FALSE(gen.exportBlob().empty());
    DirectPeerCopyConfig config;
    config.idleUnmapTimeoutS = 0.5;
    auto ctx = makeSender(config, gen);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    ASSERT_TRUE(waitMappedPeers(*ctx, 0)) << "the idle peer stays mapped";
    std::vector<Piece> const pieces{Piece{0, 4096, 64 << 10}};
    EXPECT_EQ(submit(*ctx, gen, pieces, /*seed=*/12), nullptr);
    EXPECT_EQ(ctx->stats().fallbacks, 1U);
    // On a slow host, the peer can go idle again before the write. Then the write falls back and maps the peer again.
    std::unique_ptr<TransferStatus> status;
    auto const deadline = std::chrono::steady_clock::now() + kImportTimeout;
    while (status == nullptr && std::chrono::steady_clock::now() < deadline)
    {
        ASSERT_TRUE(waitMappedPeers(*ctx, 1));
        status = submit(*ctx, gen, pieces, /*seed=*/13);
    }
    ASSERT_NE(status, nullptr);
    ASSERT_EQ(status->wait(10000), TransferState::kSUCCESS) << status->getLastStatusStr();
    EXPECT_EQ(gen.mismatches(13, pieces), 0U);
    EXPECT_TRUE(ctx->stop(5000ms));
}

// One fetch carries at most kMaxFdsPerFetch file descriptors, so a larger pool takes several fetches.
TEST_F(DirectPeerCopyGpuTest, APoolOfManyChunksMapsEveryChunk)
{
    Exporter gen(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, kMaxFdsPerFetch + 1);
    ASSERT_FALSE(gen.exportBlob().empty());
    std::uint64_t const lastChunk = gen.poolBytes() / (kMaxFdsPerFetch + 1) * kMaxFdsPerFetch;
    auto ctx = makeSender({}, gen);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    writeAndCheck(*ctx, gen,
        {Piece{0, 4096, 4096}, Piece{8192, lastChunk - 2048, 4096}, Piece{16384, lastChunk + 8192, 4096}},
        /*seed=*/16);
    EXPECT_TRUE(ctx->stop(5000ms));
}

// A CUDA graph capture in global mode on another thread refuses some driver calls of this thread, and each refusal
// invalidates the capture. The capture stays valid while this thread writes with the SM kernel, waits for the write,
// stops the agent and destroys the agent and the status.
TEST_F(DirectPeerCopyGpuTest, AGraphCaptureOnAnotherThreadStaysValid)
{
    Exporter gen(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    ASSERT_FALSE(gen.exportBlob().empty());
    DirectPeerCopyConfig config;
    config.copyMethod = DirectPeerCopyMethod::kSM_KERNEL;
    auto ctx = makeSender(config, gen);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    // The capture also refuses the synchronous copy of the preparation, so the preparation comes first.
    std::vector<Piece> const pieces{Piece{0, 4096, 64 << 10}};
    auto const request = prepareWrite(gen, pieces, /*seed=*/21);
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
    EXPECT_EQ(gen.mismatches(21, pieces), 0U);
}

// A copy kernel that cannot start keeps a copy stream busy. The worker waits for it before it unmaps the retired peer,
// and stop() cannot prove the copies complete. The destructor then ends the worker after the stop timeout and keeps the
// mapping. The copy writes the pool when it runs. stop() logs an ERROR here.
TEST_F(DirectPeerCopyGpuTest, TheDestructorDoesNotWaitForAStalledCopy)
{
    int runTimeLimit = 0;
    ASSERT_EQ(cuDeviceGetAttribute(&runTimeLimit, CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT, 0), CUDA_SUCCESS);
    if (runTimeLimit != 0)
    {
        GTEST_SKIP() << "kernels on this device have a run time limit";
    }
    Exporter gen(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    ASSERT_FALSE(gen.exportBlob().empty());
    DirectPeerCopyConfig config;
    config.copyMethod = DirectPeerCopyMethod::kSM_KERNEL;
    auto ctx = makeSender(config, gen);
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(waitMappedPeers(*ctx, 1));
    std::vector<Piece> const pieces{Piece{0, 4096, 64 << 10}};
    auto const request = prepareWrite(gen, pieces, /*seed=*/22);
    ASSERT_TRUE(request.has_value());

    GpuStall stall;
    ASSERT_TRUE(stall.started());
    auto status = ctx->trySubmit(*request);
    ASSERT_NE(status, nullptr);
    std::this_thread::sleep_for(100ms);
    ASSERT_FALSE(status->isCompleted()) << "the copy kernel ran beside the stall";
    ctx->onInvalidateRemoteAgent("gen");
    // The watchdog ends the stall at the latest after 15 s, so a destructor that waits for the copy also returns.
    std::promise<void> destroyed;
    std::thread watchdog(
        [&stall, done = destroyed.get_future()]
        {
            (void) done.wait_for(15s);
            stall.release();
        });
    auto const start = std::chrono::steady_clock::now();
    ctx.reset();
    auto const destroyMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    destroyed.set_value();
    watchdog.join();

    EXPECT_LT(destroyMs, (DirectPeerCopy::kStopTimeout + 5s).count());
    ASSERT_EQ(status->wait(10000), TransferState::kSUCCESS) << status->getLastStatusStr();
    EXPECT_EQ(gen.mismatches(22, pieces), 0U);
}
