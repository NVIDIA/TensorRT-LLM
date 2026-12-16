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

// Unit tests of DirectPeerCopy on the fake driver: an exporting agent ("gen") and a copying agent ("ctx") live in
// this process and share the fake GPU. POSIX_FD handles travel through the real handle server.

#include "fakeCudaDriver.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopyImpl.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/exportBlob.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

using namespace std::chrono_literals;
using namespace tensorrt_llm::executor::kv_cache;
using namespace tensorrt_llm::executor::kv_cache::direct;
using tensorrt_llm::executor::kv_cache::direct::test::FakeCudaDriver;

namespace
{

constexpr std::uint64_t kChunk = 2ULL << 20;
constexpr std::uint64_t kGenPool = 0x100000000000ULL;
constexpr std::uint64_t kCtxPool = 0x200000000000ULL;
constexpr unsigned kFabric = CU_MEM_HANDLE_TYPE_FABRIC;
constexpr unsigned kPosixFd = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
constexpr char kGen[] = "gen";

FakeCudaDriver& fake()
{
    return FakeCudaDriver::get();
}

template <typename Predicate>
bool eventually(Predicate predicate, std::chrono::milliseconds timeout = 5000ms)
{
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (!predicate())
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

RegisterDescs vram(std::uint64_t address, std::uint64_t size)
{
    return RegisterDescs(MemoryType::kVRAM, {MemoryDesc(address, size, 0)});
}

//! (source offset in the ctx pool, destination offset in the gen pool, bytes)
using Piece = std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>;

TransferRequest writeRequest(std::vector<Piece> const& pieces, std::string const& peer = kGen,
    TransferOp op = TransferOp::kWRITE, MemoryType type = MemoryType::kVRAM,
    std::optional<SyncMessage> sync = std::nullopt)
{
    std::vector<MemoryDesc> srcs;
    std::vector<MemoryDesc> dsts;
    for (auto const& [src, dst, bytes] : pieces)
    {
        srcs.emplace_back(kCtxPool + src, bytes, 0);
        dsts.emplace_back(kGenPool + dst, bytes, 0);
    }
    return TransferRequest(op, TransferDescs(type, srcs), TransferDescs(type, dsts), peer, std::move(sync));
}

//! `count` slices of `bytes`, sources contiguous, destinations two slices apart (a head slice pattern).
std::vector<Piece> interleaved(std::uint64_t count, std::uint64_t bytes)
{
    std::vector<Piece> pieces;
    for (std::uint64_t i = 0; i < count; ++i)
    {
        pieces.emplace_back(i * bytes, 2 * i * bytes, bytes);
    }
    return pieces;
}

class DirectPeerCopyTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        fake().reset();
    }

    void TearDown() override
    {
        mCtx.reset();
        mGen.reset();
        fake().reset();
    }

    static DirectPeerCopyConfig enabled()
    {
        DirectPeerCopyConfig config;
        config.enable = true;
        return config;
    }

    static DirectPeerCopyOptions options()
    {
        DirectPeerCopyOptions options;
        options.ops = &FakeCudaDriver::ops();
        options.deregisterTimeout = 200ms;
        options.idleScanPeriod = 5ms;
        options.reaperPollInterval = 1ms;
        options.fdFetchTimeout = 2000ms;
        options.bootId = "boot-1";
        return options;
    }

    static std::unique_ptr<DirectPeerCopy> make(std::string const& name, DirectPeerCopyConfig const& config = enabled())
    {
        return createDirectPeerCopy(config, name, 0, options());
    }

    //! The gen agent with one registered pool of `chunks` chunks, and the ctx agent with a source pool.
    void setUpPair(std::size_t chunks = 4, unsigned handleTypes = kFabric, DirectPeerCopyConfig const& ctx = enabled())
    {
        for (std::size_t i = 0; i < chunks; ++i)
        {
            fake().addAllocation(kGenPool + i * kChunk, kChunk, handleTypes);
            fake().addAllocation(kCtxPool + i * kChunk, kChunk, handleTypes);
        }
        mGen = make("gen-agent");
        mCtx = make("ctx-agent", ctx);
        ASSERT_TRUE(mGen && mCtx);
        mGen->onRegisterMemory(vram(kGenPool, chunks * kChunk));
        mCtx->onRegisterMemory(vram(kCtxPool, chunks * kChunk));
        fake().resetCounters();
    }

    void loadGen()
    {
        mCtx->onLoadRemoteAgent(kGen, mGen->localExport());
    }

    void loadAndWait()
    {
        loadGen();
        ASSERT_TRUE(eventually([&] { return mCtx->peerReady(kGen); }));
    }

    std::uint64_t fallbacks(char const* reason) const
    {
        auto const stats = mCtx->stats();
        auto it = stats.fallbacks.find(reason);
        return it == stats.fallbacks.end() ? 0 : it->second;
    }

    std::unique_ptr<DirectPeerCopy> mGen;
    std::unique_ptr<DirectPeerCopy> mCtx;
};

} // namespace

TEST_F(DirectPeerCopyTest, CreateReturnsNullWhenUnavailable)
{
    DirectPeerCopyConfig off;
    EXPECT_EQ(make("a", off), nullptr);

    fake().driverVersion = 12000;
    EXPECT_EQ(make("a"), nullptr);
    fake().driverVersion = 13000;

    fake().vmmSupported = false;
    EXPECT_EQ(make("a"), nullptr);
    fake().vmmSupported = true;

    fake().fabricSupported = false;
    fake().posixFdSupported = false;
    EXPECT_EQ(make("a"), nullptr);

    // FABRIC is advertised but cannot be used (no IMEX) and POSIX_FD is off.
    fake().fabricSupported = true;
    fake().setFault(
        [](std::string_view call) { return call == "memCreate" ? CUDA_ERROR_NOT_PERMITTED : CUDA_SUCCESS; });
    EXPECT_EQ(make("a"), nullptr);
    fake().posixFdSupported = true;
    EXPECT_NE(make("a"), nullptr);

    // The copy kernel is looked up once, at creation.
    fake().setFault(
        [](std::string_view call) { return call == "getCopyKernel" ? CUDA_ERROR_NOT_FOUND : CUDA_SUCCESS; });
    EXPECT_EQ(make("a"), nullptr);
    fake().setFault(nullptr);
}

TEST_F(DirectPeerCopyTest, ExportListsVmmRegionsWithRegistrationEpochs)
{
    fake().addAllocation(kGenPool, kChunk, kFabric);
    fake().addAllocation(kGenPool + kChunk, kChunk, kFabric);
    fake().addAllocation(kCtxPool, kChunk, 0, /*vmm=*/false);
    auto gen = make("gen-agent");
    ASSERT_NE(gen, nullptr);
    EXPECT_TRUE(gen->localExport().empty());

    gen->onRegisterMemory(vram(kCtxPool, kChunk)); // Not VMM: a copy source, never exported.
    EXPECT_TRUE(gen->localExport().empty());
    // Starts inside the first chunk: the chunk list still covers whole chunks.
    gen->onRegisterMemory(vram(kGenPool + 4096, 2 * kChunk - 4096));
    auto first = decodeExport(gen->localExport());
    ASSERT_TRUE(first.has_value());
    ASSERT_EQ(first->regions.size(), 1U);
    auto const& region = first->regions[0];
    EXPECT_EQ(region.handleType, HandleType::kFabric);
    ASSERT_EQ(region.chunks.size(), 2U);
    EXPECT_EQ(region.chunks[0].base, kGenPool);
    EXPECT_NE(region.chunks[0].fabricHandle, region.chunks[1].fabricHandle);
    EXPECT_EQ(first->header.bootId, "boot-1");
    // A FABRIC-only export needs no handle server.
    EXPECT_TRUE(first->header.socketAddress.empty());

    EXPECT_TRUE(gen->onDeregisterMemory(vram(kGenPool + 4096, 2 * kChunk - 4096)));
    EXPECT_TRUE(gen->localExport().empty());
    gen->onRegisterMemory(vram(kGenPool + 4096, 2 * kChunk - 4096));
    auto second = decodeExport(gen->localExport());
    ASSERT_TRUE(second.has_value());
    EXPECT_GT(second->regions[0].epoch, region.epoch);
}

TEST_F(DirectPeerCopyTest, CopiesSmallSlicesWithTheKernelAndLargeSegmentsWithTheCopyEngine)
{
    setUpPair();
    loadAndWait();

    auto small = mCtx->trySubmit(writeRequest(interleaved(64, 8 << 10)));
    ASSERT_NE(small, nullptr);
    EXPECT_EQ(small->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(small->isCompleted());
    EXPECT_TRUE(small->release());
    EXPECT_EQ(fake().kernelLaunches.load(), 1);
    EXPECT_EQ(fake().lastKernelUnits.load(), 64U);
    EXPECT_EQ(fake().lastKernelCtas.load(), 4U);

    // Four contiguous 512 KiB descriptors merge into one 2 MiB segment.
    auto large = mCtx->trySubmit(writeRequest({{0, kChunk, 512 << 10}, {512 << 10, kChunk + (512 << 10), 512 << 10},
        {1 << 20, kChunk + (1 << 20), 512 << 10}, {3 << 19, kChunk + (3 << 19), 512 << 10}}));
    ASSERT_NE(large, nullptr);
    EXPECT_EQ(large->wait(1000), TransferState::kSUCCESS);
    EXPECT_EQ(fake().batchCalls.load(), 1);
    EXPECT_EQ(fake().batchCopies.load(), 1);

    auto const stats = mCtx->stats();
    EXPECT_EQ(stats.smKernelSubmits, 1U);
    EXPECT_EQ(stats.smKernelBytes, 64U * (8 << 10));
    EXPECT_EQ(stats.copyEngineSubmits, 1U);
    EXPECT_EQ(stats.copyEngineBytes, kChunk);
    EXPECT_EQ(stats.mappedPeers, 1U);
    EXPECT_EQ(stats.mappedBytes, 4 * kChunk);
    EXPECT_TRUE(stats.fallbacks.empty());
    EXPECT_EQ(fake().violations.load(), 0);
}

TEST_F(DirectPeerCopyTest, ForcedMethodsAndBatchSplitting)
{
    auto sm = enabled();
    sm.copyMethod = DirectPeerCopyMethod::kSM_KERNEL;
    sm.smKernelMaxCtas = 2;
    setUpPair(4, kFabric, sm);
    loadAndWait();
    auto status = mCtx->trySubmit(writeRequest({{0, 0, kChunk}}));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(1000), TransferState::kSUCCESS);
    EXPECT_EQ(fake().kernelLaunches.load(), 1);
    EXPECT_EQ(fake().lastKernelCtas.load(), 2U);
    // A unit that is not 16-byte aligned stays on the kernel (it copies it byte by byte).
    status = mCtx->trySubmit(writeRequest({{1, 3, 100}}));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(fake().kernelLaunches.load(), 2);
    mCtx.reset();

    auto ce = enabled();
    ce.copyMethod = DirectPeerCopyMethod::kCOPY_ENGINE;
    mCtx = make("ctx-ce", ce);
    mCtx->onRegisterMemory(vram(kCtxPool, 4 * kChunk));
    loadAndWait();
    // 8192 + 1808 segments that cannot merge: two cuMemcpyBatchAsync calls.
    status = mCtx->trySubmit(writeRequest(interleaved(10000, 256)));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(1000), TransferState::kSUCCESS);
    EXPECT_EQ(fake().batchCalls.load(), 2);
    EXPECT_EQ(fake().batchCopies.load(), 10000);
    EXPECT_EQ(fake().violations.load(), 0);
}

TEST_F(DirectPeerCopyTest, EveryFallbackReasonIsCounted)
{
    setUpPair();
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(4, 4096))), nullptr);
    EXPECT_EQ(fallbacks("peer_unknown"), 1U);

    // Imports stay blocked until released: the peer is importing.
    std::mutex mutex;
    std::condition_variable cv;
    bool release = false;
    fake().setFault(
        [&](std::string_view call)
        {
            if (call == "memImport")
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return release; });
            }
            return CUDA_SUCCESS;
        });
    loadGen();
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(4, 4096))), nullptr);
    EXPECT_EQ(fallbacks("peer_importing"), 1U);
    {
        std::lock_guard<std::mutex> lock(mutex);
        release = true;
    }
    cv.notify_all();
    ASSERT_TRUE(eventually([&] { return mCtx->peerReady(kGen); }));
    fake().setFault(nullptr);

    EXPECT_EQ(mCtx->trySubmit(writeRequest({{0, 0, 4096}}, kGen, TransferOp::kREAD)), nullptr);
    EXPECT_EQ(fallbacks("not_write"), 1U);
    EXPECT_EQ(mCtx->trySubmit(writeRequest({{0, 0, 4096}}, kGen, TransferOp::kWRITE, MemoryType::kDRAM)), nullptr);
    EXPECT_EQ(fallbacks("not_vram"), 1U);
    EXPECT_EQ(
        mCtx->trySubmit(writeRequest({{0, 0, 4096}}, kGen, TransferOp::kWRITE, MemoryType::kVRAM, "note")), nullptr);
    EXPECT_EQ(fallbacks("sync_message"), 1U);
    EXPECT_EQ(mCtx->trySubmit(writeRequest({{0, 4 * kChunk, 4096}})), nullptr);
    EXPECT_EQ(fallbacks("remote_not_mapped"), 1U);
    EXPECT_EQ(mCtx->trySubmit(writeRequest({{4 * kChunk, 0, 4096}})), nullptr);
    EXPECT_EQ(fallbacks("local_not_registered"), 1U);
    // Source and destination lists that differ in a length or in their count.
    TransferDescs const source(MemoryType::kVRAM, {MemoryDesc(kCtxPool, 4096, 0)});
    TransferDescs const shortDestination(MemoryType::kVRAM, {MemoryDesc(kGenPool, 2048, 0)});
    EXPECT_EQ(mCtx->trySubmit(TransferRequest(TransferOp::kWRITE, source, shortDestination, kGen)), nullptr);
    TransferDescs const twoDestinations(
        MemoryType::kVRAM, {MemoryDesc(kGenPool, 4096, 0), MemoryDesc(kGenPool + 4096, 4096, 0)});
    EXPECT_EQ(mCtx->trySubmit(TransferRequest(TransferOp::kWRITE, source, twoDestinations, kGen)), nullptr);
    EXPECT_EQ(fallbacks("malformed_request"), 2U);
    fake().setFault(
        [](std::string_view call) { return call == "eventCreate" ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_SUCCESS; });
    EXPECT_EQ(mCtx->trySubmit(writeRequest({{0, 0, 4096}})), nullptr);
    EXPECT_EQ(fallbacks("enqueue_failed"), 1U);
    fake().setFault(nullptr);
    EXPECT_TRUE(mCtx->peerReady(kGen));
    EXPECT_TRUE(mCtx->quiesce(1000ms));
    EXPECT_EQ(mCtx->trySubmit(writeRequest({{0, 0, 4096}})), nullptr);
    EXPECT_EQ(fallbacks("shutting_down"), 1U);
    EXPECT_EQ(fake().kernelLaunches.load() + fake().batchCalls.load(), 0);
}

TEST_F(DirectPeerCopyTest, ImportFailureFailsThePeerUntilANewExport)
{
    setUpPair();
    fake().setFault(
        [](std::string_view call) { return call == "memImport" ? CUDA_ERROR_NOT_PERMITTED : CUDA_SUCCESS; });
    loadGen();
    ASSERT_TRUE(eventually([&] { return mCtx->stats().importFailures.count("CUDA_ERROR_NOT_PERMITTED") == 1; }));
    // The first chunk is the probe: nothing after it is imported.
    EXPECT_EQ(fake().imports.load(), 1);
    EXPECT_EQ(fake().addressFrees.load(), 1);
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(4, 4096))), nullptr);
    EXPECT_EQ(fallbacks("peer_failed"), 1U);

    fake().setFault(nullptr);
    loadGen(); // The same export: the peer stays failed.
    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(fake().imports.load(), 1);
    EXPECT_FALSE(mCtx->peerReady(kGen));

    // A new registration publishes a new export.
    EXPECT_TRUE(mGen->onDeregisterMemory(vram(kGenPool, 4 * kChunk)));
    mGen->onRegisterMemory(vram(kGenPool, 4 * kChunk));
    loadAndWait();
}

TEST_F(DirectPeerCopyTest, ReloadReimportsOnlyChangedRegionsAndRetiresRemovedOnes)
{
    for (std::size_t i = 0; i < 4; ++i)
    {
        fake().addAllocation(kGenPool + i * kChunk, kChunk, kFabric);
        fake().addAllocation(kCtxPool + i * kChunk, kChunk, kFabric);
    }
    mGen = make("gen-agent");
    mCtx = make("ctx-agent");
    mGen->onRegisterMemory(vram(kGenPool, 2 * kChunk));              // Region A.
    mGen->onRegisterMemory(vram(kGenPool + 2 * kChunk, 2 * kChunk)); // Region B.
    mCtx->onRegisterMemory(vram(kCtxPool, 4 * kChunk));
    fake().resetCounters();
    loadAndWait();
    EXPECT_EQ(fake().imports.load(), 4);

    // B is registered again (new epoch): only its two chunks are imported again. The reload retires the old mapping
    // of B before it returns: while the new import is blocked, writes to B fall back and writes to A go direct.
    // The hook owns the gate. The guard opens it and removes the hook on every exit path, so a failed assertion
    // cannot leave the import thread blocked.
    struct ImportGate
    {
        std::mutex mutex;
        std::condition_variable cv;
        bool open{false};

        void openGate()
        {
            {
                std::lock_guard<std::mutex> lock(mutex);
                open = true;
            }
            cv.notify_all();
        }
    };

    struct OpenOnExit
    {
        std::shared_ptr<ImportGate> gate;

        ~OpenOnExit()
        {
            gate->openGate();
            fake().setFault(nullptr);
        }
    };

    auto const gate = std::make_shared<ImportGate>();
    OpenOnExit const openOnExit{gate};
    fake().setFault(
        [gate](std::string_view call)
        {
            if (call == "memImport")
            {
                std::unique_lock<std::mutex> lock(gate->mutex);
                gate->cv.wait(lock, [&] { return gate->open; });
            }
            return CUDA_SUCCESS;
        });
    ASSERT_TRUE(mGen->onDeregisterMemory(vram(kGenPool + 2 * kChunk, 2 * kChunk)));
    mGen->onRegisterMemory(vram(kGenPool + 2 * kChunk, 2 * kChunk));
    loadGen();
    EXPECT_EQ(mCtx->trySubmit(writeRequest({{0, 2 * kChunk, 4096}})), nullptr);
    EXPECT_EQ(fallbacks("peer_importing"), 1U);
    auto toA = mCtx->trySubmit(writeRequest({{0, 0, 4096}}));
    ASSERT_NE(toA, nullptr);
    EXPECT_EQ(toA->wait(1000), TransferState::kSUCCESS);
    gate->openGate();
    ASSERT_TRUE(eventually([&] { return mCtx->peerReady(kGen) && fake().imports.load() == 6; }));
    fake().setFault(nullptr);
    EXPECT_TRUE(eventually([&] { return fake().unmaps.load() == 1; }));

    // B disappears: right after the reload, requests into it no longer go direct, and A keeps working.
    ASSERT_TRUE(mGen->onDeregisterMemory(vram(kGenPool + 2 * kChunk, 2 * kChunk)));
    loadGen();
    EXPECT_EQ(mCtx->trySubmit(writeRequest({{0, 2 * kChunk, 4096}})), nullptr);
    EXPECT_EQ(fallbacks("remote_not_mapped"), 1U);
    auto status = mCtx->trySubmit(writeRequest({{0, 0, 4096}}));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(eventually([&] { return fake().unmaps.load() == 2; }));
    EXPECT_EQ(fake().imports.load(), 6);
}

// A region is the same when its exporter and its epoch are. A peer that restarts under the same name is a new
// exporter whose epochs can repeat: every region is imported again.
TEST_F(DirectPeerCopyTest, ARestartedPeerIsImportedAgainEvenWithTheSameEpochs)
{
    setUpPair();
    loadAndWait();
    EXPECT_EQ(fake().imports.load(), 4);
    auto restarted = decodeExport(mGen->localExport());
    ASSERT_TRUE(restarted.has_value());
    restarted->header.exporterId ^= 0xFFFF;
    mCtx->onLoadRemoteAgent(kGen, encodeExport(*restarted));
    EXPECT_TRUE(eventually([&] { return mCtx->peerReady(kGen) && fake().imports.load() == 8; }));
    EXPECT_TRUE(eventually([&] { return fake().unmaps.load() == 1; }));
}

TEST_F(DirectPeerCopyTest, AnInFlightCopyKeepsItsMappingUntilItCompletes)
{
    setUpPair();
    loadAndWait();
    fake().autoComplete = false;
    auto status = mCtx->trySubmit(writeRequest(interleaved(16, 8 << 10)));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(0), TransferState::kIN_PROGRESS);
    EXPECT_FALSE(status->release());

    mCtx->onInvalidateRemoteAgent(kGen);
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(4, 4096))), nullptr);
    EXPECT_EQ(mCtx->stats().pendingUnmaps, 1U);
    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(fake().unmaps.load(), 0);

    fake().completeAll();
    EXPECT_EQ(status->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(status->release());
    EXPECT_TRUE(eventually([&] { return fake().unmaps.load() == 1 && mCtx->stats().pendingUnmaps == 0; }));
    EXPECT_EQ(fake().violations.load(), 0);
}

TEST_F(DirectPeerCopyTest, TheReaperReleasesACopyWhoseStatusWasDropped)
{
    setUpPair();
    loadAndWait();
    fake().autoComplete = false;
    {
        auto status = mCtx->trySubmit(writeRequest(interleaved(16, 8 << 10)));
        ASSERT_NE(status, nullptr);
    }
    mCtx->onInvalidateRemoteAgent(kGen);
    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(fake().unmaps.load(), 0);
    fake().completeAll();
    EXPECT_TRUE(eventually([&] { return fake().unmaps.load() == 1; }));
    EXPECT_EQ(fake().violations.load(), 0);
}

TEST_F(DirectPeerCopyTest, ConcurrentSubmitsAndRetiresNeverUnmapMemoryInUse)
{
    setUpPair();
    loadAndWait();
    fake().autoComplete = false;
    std::atomic<bool> stop{false};
    std::atomic<int> submitted{0};
    std::thread submitter(
        [&]
        {
            std::vector<std::unique_ptr<TransferStatus>> statuses;
            while (!stop.load())
            {
                if (auto status = mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10))))
                {
                    statuses.push_back(std::move(status));
                    ++submitted;
                }
                if (statuses.size() > 32)
                {
                    statuses.erase(statuses.begin(), statuses.begin() + 16);
                }
            }
        });
    std::thread reloader(
        [&]
        {
            while (!stop.load())
            {
                std::this_thread::sleep_for(5ms);
                mCtx->onInvalidateRemoteAgent(kGen);
                loadGen();
            }
        });
    std::thread completer(
        [&]
        {
            while (!stop.load())
            {
                fake().completeAll();
                std::this_thread::sleep_for(1ms);
            }
        });
    std::this_thread::sleep_for(300ms);
    stop = true;
    submitter.join();
    reloader.join();
    completer.join();
    fake().completeAll();
    EXPECT_GT(submitted.load(), 0);
    EXPECT_GT(fake().unmaps.load(), 0);
    EXPECT_EQ(fake().violations.load(), 0);
    EXPECT_TRUE(mCtx->shutdown(2000ms));
    EXPECT_EQ(fake().violations.load(), 0);
}

TEST_F(DirectPeerCopyTest, AnIdlePeerIsUnmappedAndImportedAgainOnItsNextWrite)
{
    auto config = enabled();
    config.idleUnmapTimeoutS = 0.2;
    setUpPair(4, kFabric, config);
    loadAndWait();
    ASSERT_TRUE(eventually([&] { return !mCtx->peerReady(kGen) && fake().unmaps.load() == 1; }));
    EXPECT_EQ(mCtx->stats().mappedPeers, 0U);

    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(4, 4096))), nullptr);
    EXPECT_EQ(fallbacks("peer_importing"), 1U);
    ASSERT_TRUE(eventually([&] { return mCtx->peerReady(kGen); }));
    EXPECT_GE(fake().imports.load(), 8);
    auto status = mCtx->trySubmit(writeRequest(interleaved(4, 4096)));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(1000), TransferState::kSUCCESS);
}

TEST_F(DirectPeerCopyTest, ANewPeerOnTheSameGpuReplacesTheOldOne)
{
    setUpPair();
    loadAndWait();
    // Same GPU UUID, another exporter: the gen restarted on that GPU.
    auto restarted = decodeExport(mGen->localExport());
    ASSERT_TRUE(restarted.has_value());
    restarted->header.exporterId ^= 0xFFFF;
    mCtx->onLoadRemoteAgent("gen-restarted", encodeExport(*restarted));
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(4, 4096))), nullptr);
    EXPECT_EQ(fallbacks("peer_unknown"), 1U);
    EXPECT_TRUE(eventually([&] { return fake().unmaps.load() == 1; }));
    EXPECT_TRUE(eventually([&] { return mCtx->peerReady("gen-restarted"); }));
}

TEST_F(DirectPeerCopyTest, AKernelLaunchFailureFailsTheCopyAndDisablesThePeer)
{
    setUpPair();
    loadAndWait();
    fake().setFault(
        [](std::string_view call) { return call == "launchCopyKernel" ? CUDA_ERROR_LAUNCH_FAILED : CUDA_SUCCESS; });
    auto status = mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10)));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(1000), TransferState::kFAILURE);
    EXPECT_NE(status->getLastStatusStr().find("kernel launch"), std::string::npos);
    EXPECT_TRUE(status->release());
    // The failure path of the sender waits for a bounce scatter drain: a direct status has none to wait for.
    EXPECT_TRUE(status->waitForBounceScatterDrain(0));
    fake().setFault(nullptr);
    // The peer is disabled once the failure is proven, on the thread that proves it.
    ASSERT_TRUE(eventually([&] { return !mCtx->peerReady(kGen); }));
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10))), nullptr);
    EXPECT_EQ(fallbacks("peer_disabled"), 1U);
    // A copy that fails after it was enqueued counts as a submission.
    EXPECT_EQ(mCtx->stats().smKernelSubmits, 1U);
    EXPECT_TRUE(eventually([&] { return fake().unmaps.load() == 1; }));
}

TEST_F(DirectPeerCopyTest, AFailedBatchCallCountsAsEnqueued)
{
    setUpPair();
    loadAndWait();
    fake().setFault(
        [](std::string_view call) { return call == "memcpyBatchAsync" ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS; });
    auto status = mCtx->trySubmit(writeRequest({{0, 0, kChunk}}));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(1000), TransferState::kFAILURE);
    EXPECT_NE(status->getLastStatusStr().find("cuMemcpyBatchAsync"), std::string::npos);
    EXPECT_TRUE(eventually([&] { return !mCtx->peerReady(kGen); }));
}

TEST_F(DirectPeerCopyTest, AFailedPlanUploadCountsAsEnqueued)
{
    setUpPair();
    loadAndWait();
    fake().setFault(
        [](std::string_view call) { return call == "memcpyHtoDAsync" ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS; });
    auto status = mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10)));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(1000), TransferState::kFAILURE);
    EXPECT_EQ(fake().kernelLaunches.load(), 0);
}

TEST_F(DirectPeerCopyTest, AFailedEventRecordIsProvenByDrainingTheStream)
{
    setUpPair();
    loadAndWait();
    std::mutex mutex;
    std::condition_variable cv;
    bool drain = false;
    fake().autoComplete = false;
    fake().setFault(
        [&](std::string_view call)
        {
            if (call == "eventRecord")
            {
                return CUDA_ERROR_UNKNOWN;
            }
            if (call == "streamSynchronize")
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return drain; });
            }
            return CUDA_SUCCESS;
        });
    auto status = mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10)));
    ASSERT_NE(status, nullptr);
    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(status->wait(0), TransferState::kIN_PROGRESS);
    EXPECT_FALSE(status->release());
    {
        std::lock_guard<std::mutex> lock(mutex);
        drain = true;
    }
    cv.notify_all();
    EXPECT_EQ(status->wait(2000), TransferState::kFAILURE);
    EXPECT_NE(status->getLastStatusStr().find("cuEventRecord"), std::string::npos);
    EXPECT_TRUE(status->release());
    EXPECT_GT(fake().streamSyncs.load(), 0);
    fake().setFault(nullptr);
}

TEST_F(DirectPeerCopyTest, ShutdownKeepsEverythingWhileACopyIsNotProvenComplete)
{
    setUpPair();
    loadAndWait();
    fake().autoComplete = false;
    auto status = mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10)));
    ASSERT_NE(status, nullptr);
    EXPECT_FALSE(mCtx->shutdown(50ms));
    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(fake().unmaps.load(), 0);
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10))), nullptr);

    fake().completeAll();
    EXPECT_TRUE(mCtx->shutdown(1000ms));
    EXPECT_EQ(fake().unmaps.load(), 1);
    EXPECT_EQ(status->wait(1000), TransferState::kSUCCESS);
    EXPECT_EQ(fake().violations.load(), 0);
}

TEST_F(DirectPeerCopyTest, QuiesceFencesSubmissionsAndUnmapsNothing)
{
    setUpPair();
    loadAndWait();
    fake().autoComplete = false;
    auto status = mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10)));
    ASSERT_NE(status, nullptr);
    EXPECT_FALSE(mCtx->quiesce(30ms));
    fake().completeAll();
    EXPECT_TRUE(mCtx->quiesce(1000ms));
    EXPECT_EQ(fake().unmaps.load(), 0);
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10))), nullptr);
    EXPECT_EQ(fallbacks("shutting_down"), 1U);
}

TEST_F(DirectPeerCopyTest, DeregisteringASourceWaitsForTheCopiesThatReadIt)
{
    setUpPair();
    loadAndWait();
    fake().autoComplete = false;
    auto status = mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10)));
    ASSERT_NE(status, nullptr);
    EXPECT_FALSE(mCtx->onDeregisterMemory(vram(kCtxPool, 4 * kChunk)));
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10))), nullptr);
    EXPECT_EQ(fallbacks("local_not_registered"), 1U);

    mCtx->onRegisterMemory(vram(kCtxPool, 4 * kChunk));
    auto second = mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10)));
    ASSERT_NE(second, nullptr);
    std::thread completer(
        [&]
        {
            std::this_thread::sleep_for(30ms);
            fake().completeAll();
        });
    EXPECT_TRUE(mCtx->onDeregisterMemory(vram(kCtxPool, 4 * kChunk)));
    completer.join();
}

TEST_F(DirectPeerCopyTest, PosixFdPeerIsImportedThroughTheHandleServer)
{
    // 300 chunks: two batches of file descriptors.
    setUpPair(300, kPosixFd);
    auto exported = decodeExport(mGen->localExport());
    ASSERT_TRUE(exported.has_value());
    ASSERT_EQ(exported->regions.size(), 1U);
    EXPECT_EQ(exported->regions[0].handleType, HandleType::kPosixFd);
    EXPECT_EQ(exported->header.socketAddress.front(), '@');
    loadAndWait();
    EXPECT_EQ(fake().imports.load(), 300);
    auto status = mCtx->trySubmit(writeRequest(interleaved(64, 8 << 10)));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(1000), TransferState::kSUCCESS);
    EXPECT_EQ(fake().violations.load(), 0);
}

TEST_F(DirectPeerCopyTest, PosixFdPeersMustShareHostUserAndNvlink)
{
    setUpPair(4, kPosixFd);
    auto const original = decodeExport(mGen->localExport());
    ASSERT_TRUE(original.has_value());
    auto load = [&](std::string const& peer, std::function<void(ExportHeader&)> const& edit)
    {
        auto copy = *original;
        edit(copy.header);
        mCtx->onLoadRemoteAgent(peer, encodeExport(copy));
    };
    auto importFailures = [&](char const* reason)
    {
        auto const failures = mCtx->stats().importFailures;
        auto it = failures.find(reason);
        return it == failures.end() ? 0U : it->second;
    };
    // Each edited copy gets its own GPU, so none replaces another.
    load("other-host",
        [](ExportHeader& header)
        {
            header.bootId = "boot-2";
            header.gpuUuid[0] = 0xA1;
        });
    EXPECT_EQ(importFailures("posix_fd_other_host"), 1U);
    load("other-user",
        [](ExportHeader& header)
        {
            header.uid += 1;
            header.gpuUuid[0] = 0xA2;
        });
    EXPECT_EQ(importFailures("posix_fd_other_user"), 1U);
    fake().nvlink = false;
    load("pcie-only",
        [](ExportHeader& header)
        {
            header.pciBusId = "00000000:02:00.0";
            header.gpuUuid[0] = 0xA3;
        });
    EXPECT_EQ(importFailures("posix_fd_no_nvlink"), 1U);
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(4, 4096), "pcie-only")), nullptr);
    EXPECT_EQ(fallbacks("peer_failed"), 1U);
    fake().nvlink = true;
    load("nvlink-peer",
        [](ExportHeader& header)
        {
            header.pciBusId = "00000000:03:00.0";
            header.gpuUuid[0] = 0xA4;
        });
    EXPECT_TRUE(eventually([&] { return mCtx->peerReady("nvlink-peer"); }));
    EXPECT_EQ(fake().imports.load(), 4);
}

TEST_F(DirectPeerCopyTest, ImportsWaitWhileTheAgentLoadsAPeerThroughNixl)
{
    setUpPair();
    auto remoteLoad = mCtx->remoteLoadScope();
    loadGen();
    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(fake().imports.load(), 0);
    remoteLoad.reset();
    EXPECT_TRUE(eventually([&] { return mCtx->peerReady(kGen); }));
}

TEST_F(DirectPeerCopyTest, AQuiescedExporterServesNoHandles)
{
    setUpPair(4, kPosixFd);
    EXPECT_TRUE(mGen->quiesce(100ms));
    loadGen();
    EXPECT_TRUE(eventually([&] { return mCtx->stats().importFailures.count("uds_connect_failed") == 1; }));
    EXPECT_FALSE(mCtx->peerReady(kGen));
}

TEST_F(DirectPeerCopyTest, AnUnprovableCopyDisablesThePeerAndKeepsItsMapping)
{
    setUpPair();
    loadAndWait();
    fake().setFault(
        [](std::string_view call) { return call == "eventQuery" ? CUDA_ERROR_ILLEGAL_ADDRESS : CUDA_SUCCESS; });
    auto status = mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10)));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(1000), TransferState::kFAILURE);
    EXPECT_FALSE(status->release());
    EXPECT_NE(status->getLastStatusStr().find("cannot be proven"), std::string::npos);
    EXPECT_TRUE(eventually([&] { return !mCtx->peerReady(kGen); }));
    EXPECT_EQ(mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10))), nullptr);
    EXPECT_EQ(fallbacks("peer_disabled"), 1U);
    fake().setFault(nullptr);
    status.reset();
    // The copy can still write its mapping: it stays mapped. A new export of the peer is still imported, and nothing
    // is ever proven quiet.
    ASSERT_TRUE(mGen->onDeregisterMemory(vram(kGenPool, 4 * kChunk)));
    mGen->onRegisterMemory(vram(kGenPool, 4 * kChunk));
    loadAndWait();
    EXPECT_EQ(fake().unmaps.load(), 0);
    EXPECT_FALSE(mCtx->quiesce(20ms));
}

TEST_F(DirectPeerCopyTest, QueriesRefusedDuringGraphCaptureAreRetried)
{
    setUpPair();
    loadAndWait();
    std::atomic<bool> capturing{true};
    fake().setFault([&](std::string_view call)
        { return call == "eventQuery" && capturing.load() ? CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED : CUDA_SUCCESS; });
    auto status = mCtx->trySubmit(writeRequest(interleaved(8, 8 << 10)));
    ASSERT_NE(status, nullptr);
    EXPECT_EQ(status->wait(20), TransferState::kIN_PROGRESS);
    capturing = false;
    EXPECT_EQ(status->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(mCtx->peerReady(kGen));
}
