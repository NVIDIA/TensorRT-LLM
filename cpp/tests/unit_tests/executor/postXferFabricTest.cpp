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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/postXferFabric.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace
{

using namespace tensorrt_llm::executor::kv_cache;
using ::testing::HasSubstr;

constexpr std::size_t kGran = 2ULL << 20;

template <typename Fn>
class ScopeExit
{
public:
    explicit ScopeExit(Fn fn)
        : mFn(std::move(fn))
    {
    }

    ~ScopeExit()
    {
        mFn();
    }

private:
    Fn mFn;
};

struct SerialHeaderWire
{
    char magic[4];
    std::uint32_t version;
    std::int32_t deviceId;
    std::uint32_t numChunks;
};

struct SerialChunkWire
{
    std::uint64_t remoteBase;
    std::uint64_t size;
    std::uint8_t handle[64];
};

std::string makeBlob(std::int32_t devId, std::vector<std::pair<std::uint64_t, std::uint64_t>> const& chunks,
    char const* magic = "PXF2", std::uint32_t version = 1U)
{
    SerialHeaderWire hdr{
        {magic[0], magic[1], magic[2], magic[3]}, version, devId, static_cast<std::uint32_t>(chunks.size())};
    std::string out(sizeof(hdr) + chunks.size() * sizeof(SerialChunkWire), '\0');
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    char* p = out.data() + sizeof(hdr);
    for (std::size_t i = 0; i < chunks.size(); ++i)
    {
        SerialChunkWire sc{chunks[i].first, chunks[i].second, {}};
        sc.handle[0] = static_cast<std::uint8_t>(i + 1);
        std::memcpy(p, &sc, sizeof(sc));
        p += sizeof(sc);
    }
    return out;
}

struct FakeDriverState
{
    std::mutex mu;
    std::condition_variable cv;

    int driverVersion{13000};
    int fabricSupported{1};
    std::size_t granularity{kGran};

    std::atomic<bool> failCtxSet{false};
    std::atomic<int> eventQueryFailCount{0};
    std::atomic<CUresult> eventQueryError{CUDA_ERROR_LAUNCH_FAILED};
    std::atomic<CUresult> eventQuerySteady{CUDA_SUCCESS};
    std::atomic<CUresult> eventRecordResult{CUDA_SUCCESS};
    std::atomic<CUresult> batchCopyResult{CUDA_SUCCESS};
    std::atomic<CUresult> streamSyncResult{CUDA_SUCCESS};
    std::atomic<CUresult> importResult{CUDA_SUCCESS};
    std::atomic<int> importFailAtCall{-1};
    std::atomic<int> mapFailAtCall{-1};

    // Pause hooks with protective timeout in fake driver calls.
    std::atomic<bool> pauseImport{false};
    std::atomic<bool> importEntered{false};
    std::atomic<bool> pauseStreamSync{false};
    std::atomic<bool> streamSyncEntered{false};
    std::thread::id pauseStreamSyncThreadId{};

    // Bookkeeping counters.
    std::atomic<int> ctxSetFailCalls{0};
    std::atomic<int> batchCopyCalls{0};
    std::atomic<int> streamSyncCalls{0};
    std::atomic<int> streamSyncFailCalls{0};
    std::atomic<int> eventQueryCalls{0};
    std::atomic<int> importCalls{0};
    std::atomic<int> mapCalls{0};
    std::atomic<int> activeVaReservations{0};
    std::atomic<int> activeMappedChunks{0};
    std::atomic<int> activeHandles{0};
    std::atomic<int> activeEvents{0};
    std::set<std::uint64_t> vmmBases;
    std::unordered_map<std::uint64_t, std::size_t> addrRangeSizes;

    std::uint64_t nextVa{0x200000000ULL};
    std::uint64_t nextHandle{100};
    std::uint64_t nextEvent{1};
};

FakeDriverState* gFake = nullptr;

CUresult fakeInit(unsigned int)
{
    return CUDA_SUCCESS;
}

CUresult fakeDriverGetVersion(int* v)
{
    *v = gFake->driverVersion;
    return CUDA_SUCCESS;
}

CUresult fakeGetErrorName(CUresult st, char const** pStr)
{
    switch (st)
    {
    case CUDA_SUCCESS: *pStr = "CUDA_SUCCESS"; return CUDA_SUCCESS;
    case CUDA_ERROR_NOT_READY: *pStr = "CUDA_ERROR_NOT_READY"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_CONTEXT: *pStr = "CUDA_ERROR_INVALID_CONTEXT"; return CUDA_SUCCESS;
    case CUDA_ERROR_LAUNCH_FAILED: *pStr = "CUDA_ERROR_LAUNCH_FAILED"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_VALUE: *pStr = "CUDA_ERROR_INVALID_VALUE"; return CUDA_SUCCESS;
    default: *pStr = "CUDA_ERROR_UNKNOWN"; return CUDA_SUCCESS;
    }
}

CUresult fakeDeviceGet(CUdevice* dev, int ordinal)
{
    *dev = static_cast<CUdevice>(ordinal);
    return CUDA_SUCCESS;
}

CUresult fakeDeviceGetAttribute(int* pi, CUdevice_attribute, CUdevice)
{
    *pi = gFake->fabricSupported;
    return CUDA_SUCCESS;
}

CUresult fakePrimaryCtxRetain(CUcontext* pctx, CUdevice)
{
    *pctx = reinterpret_cast<CUcontext>(0xC7A1ULL);
    return CUDA_SUCCESS;
}

CUresult fakePrimaryCtxRelease(CUdevice)
{
    return CUDA_SUCCESS;
}

CUresult fakeCtxGetCurrent(CUcontext* pctx)
{
    *pctx = nullptr;
    return CUDA_SUCCESS;
}

CUresult fakeCtxSetCurrent(CUcontext)
{
    if (gFake->failCtxSet.load())
    {
        gFake->ctxSetFailCalls.fetch_add(1);
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    return CUDA_SUCCESS;
}

CUresult fakeStreamCreate(CUstream* s, unsigned int)
{
    *s = reinterpret_cast<CUstream>(0x57EA1ULL);
    return CUDA_SUCCESS;
}

CUresult fakeStreamDestroy(CUstream)
{
    return CUDA_SUCCESS;
}

CUresult fakeStreamSync(CUstream)
{
    gFake->streamSyncCalls.fetch_add(1);
    if (gFake->pauseStreamSync.load())
    {
        std::unique_lock<std::mutex> lk(gFake->mu);
        if (gFake->pauseStreamSync.load()
            && (gFake->pauseStreamSyncThreadId == std::thread::id{}
                || gFake->pauseStreamSyncThreadId == std::this_thread::get_id()))
        {
            gFake->streamSyncEntered.store(true);
            gFake->cv.notify_all();
            gFake->cv.wait_for(lk, std::chrono::seconds(5), []() { return !gFake->pauseStreamSync.load(); });
        }
    }
    CUresult const res = gFake->streamSyncResult.load();
    if (res != CUDA_SUCCESS)
    {
        gFake->streamSyncFailCalls.fetch_add(1);
    }
    return res;
}

CUresult fakeEventCreate(CUevent* ev, unsigned int)
{
    std::lock_guard<std::mutex> lk(gFake->mu);
    *ev = reinterpret_cast<CUevent>(gFake->nextEvent++);
    gFake->activeEvents.fetch_add(1);
    return CUDA_SUCCESS;
}

CUresult fakeEventDestroy(CUevent)
{
    gFake->activeEvents.fetch_sub(1);
    return CUDA_SUCCESS;
}

CUresult fakeEventRecord(CUevent, CUstream)
{
    return gFake->eventRecordResult.load();
}

CUresult fakeEventQuery(CUevent)
{
    gFake->eventQueryCalls.fetch_add(1);
    int rem = gFake->eventQueryFailCount.load();
    while (rem > 0)
    {
        if (gFake->eventQueryFailCount.compare_exchange_weak(rem, rem - 1))
        {
            return gFake->eventQueryError.load();
        }
    }
    return gFake->eventQuerySteady.load();
}

CUresult fakePointerGetAttribute(void* data, CUpointer_attribute, CUdeviceptr)
{
    *reinterpret_cast<int*>(data) = 0;
    return CUDA_SUCCESS;
}

CUresult fakeMemGetAddressRange(CUdeviceptr* pbase, std::size_t* psize, CUdeviceptr dptr)
{
    std::lock_guard<std::mutex> lk(gFake->mu);
    auto it = gFake->addrRangeSizes.find(static_cast<std::uint64_t>(dptr));
    if (it == gFake->addrRangeSizes.end())
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *pbase = dptr;
    *psize = it->second;
    return CUDA_SUCCESS;
}

CUresult fakeMemRetainAllocationHandle(CUmemGenericAllocationHandle* h, void* addr)
{
    std::lock_guard<std::mutex> lk(gFake->mu);
    if (gFake->vmmBases.find(reinterpret_cast<std::uint64_t>(addr)) == gFake->vmmBases.end())
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *h = static_cast<CUmemGenericAllocationHandle>(gFake->nextHandle++);
    gFake->activeHandles.fetch_add(1);
    return CUDA_SUCCESS;
}

CUresult fakeMemGetGranularity(std::size_t* gran, CUmemAllocationProp const*, CUmemAllocationGranularity_flags)
{
    *gran = gFake->granularity;
    return CUDA_SUCCESS;
}

CUresult fakeMemCreate(CUmemGenericAllocationHandle* h, std::size_t, CUmemAllocationProp const*, unsigned long long)
{
    std::lock_guard<std::mutex> lk(gFake->mu);
    *h = static_cast<CUmemGenericAllocationHandle>(gFake->nextHandle++);
    gFake->activeHandles.fetch_add(1);
    return CUDA_SUCCESS;
}

CUresult fakeMemExport(void* fh, CUmemGenericAllocationHandle, CUmemAllocationHandleType, unsigned long long)
{
    std::memset(fh, 0x42, sizeof(CUmemFabricHandle));
    return CUDA_SUCCESS;
}

CUresult fakeMemImport(CUmemGenericAllocationHandle* h, void*, CUmemAllocationHandleType)
{
    int const call = gFake->importCalls.fetch_add(1);
    if (gFake->pauseImport.load())
    {
        std::unique_lock<std::mutex> lk(gFake->mu);
        gFake->importEntered.store(true);
        gFake->cv.notify_all();
        gFake->cv.wait_for(lk, std::chrono::seconds(5), []() { return !gFake->pauseImport.load(); });
    }
    if (gFake->importFailAtCall.load() == call)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult const res = gFake->importResult.load();
    if (res != CUDA_SUCCESS)
    {
        return res;
    }
    std::lock_guard<std::mutex> lk(gFake->mu);
    *h = static_cast<CUmemGenericAllocationHandle>(gFake->nextHandle++);
    gFake->activeHandles.fetch_add(1);
    return CUDA_SUCCESS;
}

CUresult fakeMemAddressReserve(CUdeviceptr* ptr, std::size_t size, std::size_t, CUdeviceptr, unsigned long long)
{
    std::lock_guard<std::mutex> lk(gFake->mu);
    *ptr = static_cast<CUdeviceptr>(gFake->nextVa);
    gFake->nextVa += size + kGran;
    gFake->activeVaReservations.fetch_add(1);
    return CUDA_SUCCESS;
}

CUresult fakeMemAddressFree(CUdeviceptr, std::size_t)
{
    gFake->activeVaReservations.fetch_sub(1);
    return CUDA_SUCCESS;
}

CUresult fakeMemMap(CUdeviceptr, std::size_t, std::size_t, CUmemGenericAllocationHandle, unsigned long long)
{
    int const call = gFake->mapCalls.fetch_add(1);
    if (gFake->mapFailAtCall.load() == call)
    {
        return CUDA_ERROR_INVALID_VALUE;
    }
    gFake->activeMappedChunks.fetch_add(1);
    return CUDA_SUCCESS;
}

CUresult fakeMemUnmap(CUdeviceptr, std::size_t)
{
    gFake->activeMappedChunks.fetch_sub(1);
    return CUDA_SUCCESS;
}

CUresult fakeMemSetAccess(CUdeviceptr, std::size_t, CUmemAccessDesc const*, std::size_t)
{
    return CUDA_SUCCESS;
}

CUresult fakeMemRelease(CUmemGenericAllocationHandle)
{
    gFake->activeHandles.fetch_sub(1);
    return CUDA_SUCCESS;
}

CUresult fakeLaunchBatchCopy(CUdeviceptr*, CUdeviceptr*, std::size_t*, std::size_t, CUstream)
{
    gFake->batchCopyCalls.fetch_add(1);
    return gFake->batchCopyResult.load();
}

CudaDriverOps makeFakeOps()
{
    return CudaDriverOps{
        /*init=*/&fakeInit,
        /*driverGetVersion=*/&fakeDriverGetVersion,
        /*getErrorName=*/&fakeGetErrorName,
        /*deviceGet=*/&fakeDeviceGet,
        /*deviceGetAttribute=*/&fakeDeviceGetAttribute,
        /*devicePrimaryCtxRetain=*/&fakePrimaryCtxRetain,
        /*devicePrimaryCtxRelease=*/&fakePrimaryCtxRelease,
        /*ctxGetCurrent=*/&fakeCtxGetCurrent,
        /*ctxSetCurrent=*/&fakeCtxSetCurrent,
        /*streamCreate=*/&fakeStreamCreate,
        /*streamDestroy=*/&fakeStreamDestroy,
        /*streamSynchronize=*/&fakeStreamSync,
        /*eventCreate=*/&fakeEventCreate,
        /*eventDestroy=*/&fakeEventDestroy,
        /*eventRecord=*/&fakeEventRecord,
        /*eventQuery=*/&fakeEventQuery,
        /*pointerGetAttribute=*/&fakePointerGetAttribute,
        /*memGetAddressRange=*/&fakeMemGetAddressRange,
        /*memRetainAllocationHandle=*/&fakeMemRetainAllocationHandle,
        /*memGetAllocationGranularity=*/&fakeMemGetGranularity,
        /*memCreate=*/&fakeMemCreate,
        /*memExportToShareableHandle=*/&fakeMemExport,
        /*memImportFromShareableHandle=*/&fakeMemImport,
        /*memAddressReserve=*/&fakeMemAddressReserve,
        /*memAddressFree=*/&fakeMemAddressFree,
        /*memMap=*/&fakeMemMap,
        /*memUnmap=*/&fakeMemUnmap,
        /*memSetAccess=*/&fakeMemSetAccess,
        /*memRelease=*/&fakeMemRelease,
        /*launchBatchCopy=*/&fakeLaunchBatchCopy,
    };
}

class PostXferFabricFixture : public ::testing::Test
{
protected:
    void SetUp() override
    {
        state = std::make_unique<FakeDriverState>();
        gFake = state.get();
        ops = makeFakeOps();
    }

    void TearDown() override
    {
        gFake = nullptr;
        state.reset();
    }

    bool waitUntil(std::function<bool()> const& pred, int timeoutMs = 2000)
    {
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (!pred())
        {
            if (std::chrono::steady_clock::now() >= deadline)
            {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    }

    std::shared_ptr<PostXferFabricTransport> createReadyTransport(std::uint64_t srcVmmBase = 0x10000000ULL,
        std::uint64_t dstBase = 0x40000000ULL, std::int64_t workerShutdownTimeoutMs = 5000)
    {
        auto t = PostXferFabricTransport::tryCreate("agent0", 0, &ops, workerShutdownTimeoutMs);
        EXPECT_NE(t, nullptr);
        state->vmmBases.insert(srcVmmBase);
        state->addrRangeSizes[srcVmmBase] = kGran;
        VramRegionMap localRegs;
        localRegs[srcVmmBase] = {kGran, 0}; // single-chunk VMM (chunkSize == 0)
        t->registerLocalRegions(localRegs);
        std::string const blob = makeBlob(1, {{dstBase, kGran}});
        std::vector<VramRegionMeta> const remoteRegs{{dstBase, kGran, 0}};
        t->enqueueImportPeer("peer1", blob, remoteRegs);
        EXPECT_TRUE(waitUntil([&]() { return t->hasPeer("peer1"); }));
        return t;
    }

    std::unique_ptr<FakeDriverState> state;
    CudaDriverOps ops{};
};

TEST(ParseFabricBlobTest, RejectsMalformedAndAcceptsValidBlobs)
{
    ParsedFabricBlob out;
    EXPECT_FALSE(parseFabricBlob("", out));
    EXPECT_FALSE(parseFabricBlob("PXF2", out));
    EXPECT_FALSE(parseFabricBlob(makeBlob(0, {{0x1000000ULL, kGran}}, "BAD!"), out));
    EXPECT_FALSE(parseFabricBlob(makeBlob(0, {{0x1000000ULL, kGran}}, "PXF2", 2U), out));
    EXPECT_FALSE(parseFabricBlob(makeBlob(-1, {{0x1000000ULL, kGran}}), out));
    EXPECT_FALSE(parseFabricBlob(makeBlob(0, {}), out));

    std::string validBlob = makeBlob(1, {{0x1000000ULL, kGran}, {0x1000000ULL + kGran, kGran}});
    EXPECT_FALSE(parseFabricBlob(validBlob.substr(0, validBlob.size() - 1), out));
    EXPECT_FALSE(parseFabricBlob(validBlob + "x", out));
    EXPECT_FALSE(parseFabricBlob(makeBlob(0, {{0x1000000ULL, 0}}), out));
    EXPECT_FALSE(parseFabricBlob(makeBlob(0, {{std::numeric_limits<std::uint64_t>::max() - 16, 32}}), out));
    EXPECT_FALSE(parseFabricBlob(makeBlob(0, {{0x2000000ULL, kGran}, {0x1000000ULL, kGran}}), out));
    EXPECT_FALSE(parseFabricBlob(makeBlob(0, {{0x1000000ULL, kGran}, {0x1000000ULL + 4096, kGran}}), out));
    EXPECT_FALSE(parseFabricBlob(makeBlob(0, {{0x1000000ULL, kGran + 4096}}), out, kGran));

    ASSERT_TRUE(parseFabricBlob(validBlob, out, kGran));
    EXPECT_EQ(out.deviceId, 1);
    ASSERT_EQ(out.chunks.size(), 2U);
    EXPECT_EQ(out.chunks[0].remoteBase, 0x1000000ULL);
    EXPECT_EQ(out.chunks[1].remoteBase, 0x1000000ULL + kGran);
}

TEST_F(PostXferFabricFixture, AsyncImportNonBlockingCancellationAndRaiiCleanup)
{
    auto t = PostXferFabricTransport::tryCreate("agent0", 0, &ops);
    ASSERT_NE(t, nullptr);

    ScopeExit unblockImport(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseImport.store(false);
            }
            state->cv.notify_all();
        });

    state->pauseImport.store(true);
    std::string const blob = makeBlob(1, {{0x40000000ULL, kGran}, {0x40000000ULL + kGran, kGran}});
    std::vector<VramRegionMeta> const remoteRegs{{0x40000000ULL, 2 * kGran, kGran}};

    // enqueueImportPeer returns immediately even while cuMemImportFromShareableHandle is blocked.
    t->enqueueImportPeer("peer1", blob, remoteRegs);
    EXPECT_EQ(t->getPeerState("peer1"), PeerFabricState::kImporting);
    EXPECT_FALSE(t->hasPeer("peer1"));
    ASSERT_TRUE(waitUntil([&]() { return state->importEntered.load(); }));

    // While importing, trySubmitWrite falls back cleanly to NIXL without blocking on the import.
    state->vmmBases.insert(0x10000000ULL);
    state->addrRangeSizes[0x10000000ULL] = kGran;
    t->registerLocalRegions({{0x10000000ULL, {kGran, 0}}});
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    EXPECT_EQ(t->trySubmitWrite("peer1", src, dst), nullptr);
    EXPECT_EQ(t->getFallbackCount(), 1U);

    // Forgetting peer mid-import cancels the job and cleans up partial VA reservations/handles via RAII.
    t->forgetPeer("peer1");
    EXPECT_EQ(t->getPeerState("peer1"), PeerFabricState::kNone);
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->pauseImport.store(false);
    }
    state->cv.notify_all();
    ASSERT_TRUE(
        waitUntil([&]() { return state->activeVaReservations.load() == 0 && state->activeHandles.load() == 0; }));
    EXPECT_FALSE(t->hasPeer("peer1"));

    // Mid-import cuMemMap failure cleans up VA reservation and imported handle without leaks, and reaches kFailed.
    state->mapFailAtCall.store(state->mapCalls.load());
    t->enqueueImportPeer("peer_bad", blob, remoteRegs);
    ASSERT_TRUE(waitUntil([&]() { return t->getPeerState("peer_bad") == PeerFabricState::kFailed; }));
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    t->shutdown();
}

TEST_F(PostXferFabricFixture, BoundedShutdownDoesNotHangOnStalledImport)
{
    auto t = PostXferFabricTransport::tryCreate("agent0", 0, &ops, /*workerShutdownTimeoutMs=*/40);
    ASSERT_NE(t, nullptr);

    ScopeExit unblockImport(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseImport.store(false);
            }
            state->cv.notify_all();
        });

    state->pauseImport.store(true);
    std::string const blob = makeBlob(1, {{0x40000000ULL, kGran}});
    std::vector<VramRegionMeta> const remoteRegs{{0x40000000ULL, kGran, 0}};
    t->enqueueImportPeer("peer_hang", blob, remoteRegs);
    ASSERT_TRUE(waitUntil([&]() { return state->importEntered.load(); }));

    auto const t0 = std::chrono::steady_clock::now();
    t->shutdown();
    auto const elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(elapsedMs, 1000);
    EXPECT_TRUE(t->isShutdown());
    EXPECT_FALSE(t->isStreamDrained());

    // Release the blocked import and verify the detached worker cleans up its partial reservation cleanly.
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->pauseImport.store(false);
    }
    state->cv.notify_all();
    ASSERT_TRUE(
        waitUntil([&]() { return state->activeVaReservations.load() == 0 && state->activeHandles.load() == 0; }));
}

TEST_F(PostXferFabricFixture, NonVmmSourceFallsBackWhileSingleChunkVmmSucceeds)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL);
    constexpr std::uint64_t kNonVmmBase = 0x30000000ULL;
    state->addrRangeSizes[kNonVmmBase] = 4096;
    t->registerLocalRegions({{kNonVmmBase, {4096, 0}}});

    TransferDescs nonVmmSrc{MemoryType::kVRAM, {MemoryDesc{kNonVmmBase, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    EXPECT_EQ(t->trySubmitWrite("peer1", nonVmmSrc, dst), nullptr);
    EXPECT_EQ(t->getSubmitCount(), 0U);
    EXPECT_EQ(t->getFallbackCount(), 1U);

    TransferDescs dramSrc{MemoryType::kDRAM, {MemoryDesc{kNonVmmBase, 4096, 0}}};
    TransferDescs dramDst{MemoryType::kDRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    EXPECT_EQ(t->trySubmitWrite("peer1", dramSrc, dramDst), nullptr);
    EXPECT_EQ(t->getFallbackCount(), 1U);

    TransferDescs vmmSrc{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    auto st = t->trySubmitWrite("peer1", vmmSrc, dst);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(st->release());
    EXPECT_EQ(t->getSubmitCount(), 1U);
    EXPECT_EQ(t->getTotalBytes(), 4096U);
    t->shutdown();
}

TEST_F(PostXferFabricFixture, TransientEventQueryErrorKeepsEventUntilRetryProvesCompletion)
{
    auto t = createReadyTransport();
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    auto st = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st, nullptr);

    state->eventQueryFailCount.store(2);
    state->eventQueryError.store(CUDA_ERROR_LAUNCH_FAILED);
    EXPECT_EQ(st->wait(1000), TransferState::kFAILURE);
    EXPECT_THAT(st->getLastStatusStr(), HasSubstr("CUDA_ERROR_LAUNCH_FAILED"));

    EXPECT_FALSE(st->release());
    EXPECT_TRUE(st->release());
    EXPECT_EQ(st->wait(0), TransferState::kFAILURE);
    EXPECT_THAT(st->getLastStatusStr(), HasSubstr("CUDA_ERROR_LAUNCH_FAILED"));
    t->shutdown();
    EXPECT_EQ(state->activeEvents.load(), 0);
}

TEST_F(PostXferFabricFixture, BatchCopyErrorUsesNonBlockingFenceBeforeFallbackOrFencesIfBusy)
{
    auto t = createReadyTransport();
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};

    // Case 1: cuMemcpyBatchAsync fails, fence event query is instantaneously CUDA_SUCCESS -> safe NIXL fallback.
    state->batchCopyResult.store(CUDA_ERROR_INVALID_VALUE);
    state->eventRecordResult.store(CUDA_SUCCESS);
    state->eventQuerySteady.store(CUDA_SUCCESS);
    EXPECT_EQ(t->trySubmitWrite("peer1", src, dst), nullptr);
    EXPECT_EQ(t->getFallbackCount(), 1U);
    EXPECT_EQ(t->getSubmitCount(), 0U);

    // Case 2: cuMemcpyBatchAsync fails, stream still busy (NOT_READY) -> returns failure status immediately
    // without blocking submit; release() returns false until event completes, then returns true.
    state->eventQuerySteady.store(CUDA_ERROR_NOT_READY);
    auto stBusy = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(stBusy, nullptr);
    EXPECT_EQ(stBusy->wait(0), TransferState::kFAILURE);
    EXPECT_THAT(stBusy->getLastStatusStr(), HasSubstr("cuMemcpyBatchAsync"));
    EXPECT_FALSE(stBusy->release());
    state->eventQuerySteady.store(CUDA_SUCCESS);
    EXPECT_TRUE(stBusy->release());
    EXPECT_EQ(t->getSubmitCount(), 0U);

    // Case 3: cuMemcpyBatchAsync fails AND fence cuEventRecord fails -> returns unresolved status immediately
    // and schedules background drain without blocking submit or release.
    state->eventRecordResult.store(CUDA_ERROR_LAUNCH_FAILED);
    state->streamSyncResult.store(CUDA_ERROR_LAUNCH_FAILED);
    auto stUnres = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(stUnres, nullptr);
    EXPECT_EQ(stUnres->wait(0), TransferState::kFAILURE);
    EXPECT_FALSE(stUnres->release());

    // Once background stream drain succeeds, release() observes drained sequence non-blockingly.
    state->streamSyncResult.store(CUDA_SUCCESS);
    ASSERT_TRUE(waitUntil([&]() { return stUnres->release(); }));
    t->shutdown();
}

TEST_F(PostXferFabricFixture, UnresolvedReleaseNeverBlocksOnPausedBackgroundDrain)
{
    auto t = createReadyTransport();
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};

    ScopeExit unblockSync(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseStreamSync.store(false);
            }
            state->cv.notify_all();
        });

    state->eventRecordResult.store(CUDA_ERROR_LAUNCH_FAILED);
    state->pauseStreamSync.store(true);
    state->streamSyncResult.store(CUDA_SUCCESS);

    auto const t0 = std::chrono::steady_clock::now();
    auto st = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->wait(0), TransferState::kFAILURE);
    ASSERT_TRUE(waitUntil([&]() { return state->streamSyncEntered.load(); }));

    // Even while background drain is paused in cuStreamSynchronize, release() returns false immediately.
    EXPECT_FALSE(st->release());
    auto const elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(elapsedMs, 500);

    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->pauseStreamSync.store(false);
    }
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil([&]() { return st->release(); }));
    t->shutdown();
}

TEST_F(PostXferFabricFixture, ShutdownStartDoesNotProveCompletionBeforeDrainOrAfterFailedDrain)
{
    auto t = createReadyTransport();
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};

    // Trigger cuEventRecord failure while streamSynchronize fails.
    state->eventRecordResult.store(CUDA_ERROR_LAUNCH_FAILED);
    state->streamSyncResult.store(CUDA_ERROR_LAUNCH_FAILED);
    auto st = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->wait(0), TransferState::kFAILURE);
    EXPECT_EQ(t->getSubmitCount(), 0U);
    EXPECT_EQ(t->getTotalBytes(), 0U);
    EXPECT_FALSE(st->release());

    // Start shutdown() paused before streamSynchronize completes; scope pause strictly to
    // shutdownThread so background async-drain retries cannot intercept the pause.
    state->streamSyncEntered.store(false);
    std::thread shutdownThread(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseStreamSyncThreadId = std::this_thread::get_id();
                state->pauseStreamSync.store(true);
            }
            t->shutdown();
        });
    ScopeExit joinShutdown(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseStreamSync.store(false);
                state->pauseStreamSyncThreadId = std::thread::id{};
            }
            state->cv.notify_all();
            if (shutdownThread.joinable())
            {
                shutdownThread.join();
            }
        });

    ASSERT_TRUE(waitUntil([&]() { return state->streamSyncEntered.load() && t->isShutdown(); }));
    EXPECT_FALSE(t->isStreamDrained());
    // release() MUST NOT treat the start of shutdown as proof of DMA completion.
    EXPECT_FALSE(st->release());

    // Resume shutdown with streamSynchronize still failing -> release() MUST STILL return false!
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->pauseStreamSync.store(false);
    }
    state->cv.notify_all();
    shutdownThread.join();
    EXPECT_TRUE(t->isShutdown());
    EXPECT_FALSE(t->isStreamDrained());
    EXPECT_FALSE(st->release());

    // Once a subsequent drain succeeds, release() retires and destructor frees resources.
    state->streamSyncResult.store(CUDA_SUCCESS);
    EXPECT_TRUE(st->release());
    EXPECT_TRUE(t->isStreamDrained());
}

TEST_F(PostXferFabricFixture, ForgetPeerRetainsMappingWhenContextBindOrStreamSyncFails)
{
    auto t = createReadyTransport();
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    auto st = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(st->release());

    // Path 1: context bind fails during forgetPeer -> fence event cannot be recorded and drain fails.
    int const ctxFailsBefore = state->ctxSetFailCalls.load();
    state->failCtxSet.store(true);
    t->forgetPeer("peer1");
    EXPECT_FALSE(t->hasPeer("peer1"));
    // Wait for reaper to actually attempt and fail context binding (no fixed sleep).
    ASSERT_TRUE(waitUntil([&]() { return state->ctxSetFailCalls.load() >= ctxFailsBefore + 2; }));
    EXPECT_EQ(t->pendingDetachedPeerCount(), 1U);
    EXPECT_GT(state->activeMappedChunks.load(), 0);
    EXPECT_GT(state->activeVaReservations.load(), 0);

    // Path 2: install streamSync failure BEFORE clearing context fault so reaper cannot race a success.
    int const syncFailsBefore = state->streamSyncFailCalls.load();
    state->streamSyncResult.store(CUDA_ERROR_LAUNCH_FAILED);
    state->failCtxSet.store(false);
    ASSERT_TRUE(waitUntil([&]() { return state->streamSyncFailCalls.load() >= syncFailsBefore + 1; }));
    EXPECT_EQ(t->pendingDetachedPeerCount(), 1U);
    EXPECT_GT(state->activeMappedChunks.load(), 0);

    // Once streamSynchronize succeeds, background reaper unmaps and frees all handles cleanly.
    state->streamSyncResult.store(CUDA_SUCCESS);
    ASSERT_TRUE(
        waitUntil([&]() { return t->pendingDetachedPeerCount() == 0 && state->activeMappedChunks.load() == 0; }));
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    t->shutdown();
}

TEST_F(PostXferFabricFixture, RegisteredBoundsUpdateInPlaceWithoutReimport)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL);
    int const importsBefore = state->importCalls.load();
    int const syncsBefore = state->streamSyncCalls.load();

    std::string const blob = makeBlob(1, {{0x40000000ULL, kGran}});
    std::vector<VramRegionMeta> const narrowed{{0x40000000ULL, 4096, 0}};
    t->enqueueImportPeer("peer1", blob, narrowed);
    EXPECT_TRUE(t->hasPeer("peer1"));
    EXPECT_EQ(state->importCalls.load(), importsBefore);
    EXPECT_EQ(state->streamSyncCalls.load(), syncsBefore);

    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dstOut{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL + 4096, 4096, 1}}};
    EXPECT_EQ(t->trySubmitWrite("peer1", src, dstOut), nullptr);
    EXPECT_EQ(t->getFallbackCount(), 1U);
    t->shutdown();
}

} // namespace
