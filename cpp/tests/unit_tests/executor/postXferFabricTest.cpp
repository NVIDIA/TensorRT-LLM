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

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(__linux__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#define TLLM_POSTXFER_TEST_HAS_OOM_INJECTOR 1

namespace
{
// Thread-local allocation fault injector for deterministic OOM testing in this host gtest binary.
// When `tFailAllocCountdown > 0`, the N-th `operator new` on this thread throws std::bad_alloc.
// When `tFailAllAllocs` is true, every `operator new` on this thread throws std::bad_alloc.
thread_local int tFailAllocCountdown{0};
thread_local bool tFailAllAllocs{false};
std::atomic<bool> gFailAllocsOnWorkerThread{false};
thread_local bool tIsTestMainThread{false};
} // namespace

void* operator new(std::size_t size)
{
    if (tFailAllAllocs || (!tIsTestMainThread && gFailAllocsOnWorkerThread.load(std::memory_order_acquire)))
    {
        throw std::bad_alloc{};
    }
    if (tFailAllocCountdown > 0)
    {
        if (--tFailAllocCountdown == 0)
        {
            throw std::bad_alloc{};
        }
    }
    size = std::max(size, std::size_t{1});
    while (true)
    {
        if (auto* memory = std::malloc(size))
        {
            return memory;
        }
        auto const handler = std::get_new_handler();
        if (!handler)
        {
            throw std::bad_alloc{};
        }
        handler();
    }
}

void operator delete(void* memory) noexcept
{
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept
{
    std::free(memory);
}
#else
#define TLLM_POSTXFER_TEST_HAS_OOM_INJECTOR 0
#endif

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
    std::atomic<bool> failWorkerStart{false};
    std::atomic<int> eventQueryFailCount{0};
    std::atomic<CUresult> eventQueryError{CUDA_ERROR_LAUNCH_FAILED};
    std::atomic<CUresult> eventQuerySteady{CUDA_SUCCESS};
    std::atomic<CUresult> eventRecordResult{CUDA_SUCCESS};
    std::atomic<CUresult> batchCopyResult{CUDA_SUCCESS};
    std::atomic<CUresult> streamSyncResult{CUDA_SUCCESS};
    std::atomic<CUresult> importResult{CUDA_SUCCESS};
    std::atomic<int> importFailAtCall{-1};
    std::atomic<int> mapFailAtCall{-1};

    // Pause hooks with protective timeouts in fake driver calls.
    std::atomic<bool> pauseImport{false};
    std::atomic<bool> importEntered{false};
    std::atomic<bool> pauseStreamSync{false};
    std::atomic<bool> streamSyncEntered{false};
    std::atomic<bool> pauseStreamSyncOnlyAfterShutdown{false};
    std::atomic<bool> pauseStreamSyncPerCall{false};
    std::atomic<int> streamSyncReleasedCount{0};
    std::atomic<int> streamSyncPausedCall{0};
    std::atomic<bool> pauseSetAccess{false};
    std::atomic<bool> setAccessEntered{false};
    std::atomic<bool> setAccessReturned{false};
    std::atomic<bool> importPublishLockEntered{false};
    std::function<CUresult()> eventRecordHook;
    std::function<void()> afterEventCreateHook;
    std::function<CUresult(int)> streamSyncResultHook;
    PostXferFabricTransport const* observedTransport{nullptr};

    // Bookkeeping counters.
    std::atomic<int> primaryCtxRetainCalls{0};
    std::atomic<int> primaryCtxReleaseCalls{0};
    std::atomic<int> streamCreateCalls{0};
    std::atomic<int> streamDestroyCalls{0};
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
    std::vector<std::uint64_t> reservedVas;
    // Fixed-capacity log so fakeMemUnmap never calls operator new under worker OOM injection.
    std::array<std::uint64_t, 256> unmappedVas{};
    std::size_t unmappedVaCount{0};

    [[nodiscard]] bool hasUnmappedVa(std::uint64_t va) const
    {
        auto const end = unmappedVas.begin() + static_cast<std::ptrdiff_t>(unmappedVaCount);
        return std::find(unmappedVas.begin(), end, va) != end;
    }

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
    gFake->primaryCtxRetainCalls.fetch_add(1);
    *pctx = reinterpret_cast<CUcontext>(0xC7A1ULL);
    return CUDA_SUCCESS;
}

CUresult fakePrimaryCtxRelease(CUdevice)
{
    gFake->primaryCtxReleaseCalls.fetch_add(1);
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
    gFake->streamCreateCalls.fetch_add(1);
    *s = reinterpret_cast<CUstream>(0x57EA1ULL);
    return CUDA_SUCCESS;
}

CUresult fakeStreamDestroy(CUstream)
{
    gFake->streamDestroyCalls.fetch_add(1);
    return CUDA_SUCCESS;
}

CUresult fakeStreamSync(CUstream)
{
    int const callIdx = gFake->streamSyncCalls.fetch_add(1) + 1;
    if (gFake->pauseStreamSyncPerCall.load())
    {
        std::unique_lock<std::mutex> lk(gFake->mu);
        if (gFake->pauseStreamSyncPerCall.load() && callIdx > gFake->streamSyncReleasedCount.load())
        {
            gFake->streamSyncPausedCall.store(callIdx);
            gFake->streamSyncEntered.store(true);
            gFake->cv.notify_all();
            gFake->cv.wait_for(lk, std::chrono::seconds(5),
                [&]()
                { return !gFake->pauseStreamSyncPerCall.load() || gFake->streamSyncReleasedCount.load() >= callIdx; });
        }
    }
    else if (gFake->pauseStreamSync.load())
    {
        bool const allowPause = !gFake->pauseStreamSyncOnlyAfterShutdown.load()
            || (gFake->observedTransport != nullptr && gFake->observedTransport->isShutdown());
        if (allowPause)
        {
            std::unique_lock<std::mutex> lk(gFake->mu);
            if (gFake->pauseStreamSync.load())
            {
                gFake->streamSyncEntered.store(true);
                gFake->cv.notify_all();
                gFake->cv.wait_for(lk, std::chrono::seconds(5), []() { return !gFake->pauseStreamSync.load(); });
            }
        }
    }
    std::function<CUresult(int)> hook;
    {
        std::lock_guard<std::mutex> lk(gFake->mu);
        hook = gFake->streamSyncResultHook;
    }
    CUresult const res = hook ? hook(callIdx) : gFake->streamSyncResult.load();
    if (res != CUDA_SUCCESS)
    {
        gFake->streamSyncFailCalls.fetch_add(1);
    }
    return res;
}

CUresult fakeEventCreate(CUevent* ev, unsigned int)
{
    std::function<void()> hook;
    {
        std::lock_guard<std::mutex> lk(gFake->mu);
        *ev = reinterpret_cast<CUevent>(gFake->nextEvent++);
        gFake->activeEvents.fetch_add(1);
        hook = gFake->afterEventCreateHook;
    }
    if (hook)
    {
        hook();
    }
    return CUDA_SUCCESS;
}

CUresult fakeEventDestroy(CUevent)
{
    gFake->activeEvents.fetch_sub(1);
    return CUDA_SUCCESS;
}

CUresult fakeEventRecord(CUevent, CUstream)
{
    std::function<CUresult()> hook;
    {
        std::lock_guard<std::mutex> lk(gFake->mu);
        hook = gFake->eventRecordHook;
    }
    if (hook)
    {
        return hook();
    }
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
    gFake->reservedVas.push_back(gFake->nextVa);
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

CUresult fakeMemUnmap(CUdeviceptr ptr, std::size_t)
{
    {
        std::lock_guard<std::mutex> lk(gFake->mu);
        if (gFake->unmappedVaCount < gFake->unmappedVas.size())
        {
            gFake->unmappedVas[gFake->unmappedVaCount++] = static_cast<std::uint64_t>(ptr);
        }
    }
    gFake->activeMappedChunks.fetch_sub(1);
    return CUDA_SUCCESS;
}

CUresult fakeMemSetAccess(CUdeviceptr, std::size_t, CUmemAccessDesc const*, std::size_t)
{
    if (gFake->pauseSetAccess.load())
    {
        std::unique_lock<std::mutex> lk(gFake->mu);
        gFake->setAccessEntered.store(true);
        gFake->cv.notify_all();
        gFake->cv.wait_for(lk, std::chrono::seconds(5), []() { return !gFake->pauseSetAccess.load(); });
    }
    gFake->setAccessReturned.store(true);
    gFake->cv.notify_all();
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

void fakeOnBeforeImportPublishLock()
{
    if (gFake != nullptr)
    {
        gFake->importPublishLockEntered.store(true, std::memory_order_release);
        gFake->cv.notify_all();
    }
}

bool fakeOnBeforeWorkerStart()
{
    return gFake == nullptr || !gFake->failWorkerStart.load(std::memory_order_acquire);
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
        /*onBeforeImportPublishLock=*/&fakeOnBeforeImportPublishLock,
        /*onBeforeWorkerStart=*/&fakeOnBeforeWorkerStart,
    };
}

class PostXferFabricFixture : public ::testing::Test
{
protected:
    void SetUp() override
    {
#if TLLM_POSTXFER_TEST_HAS_OOM_INJECTOR
        tIsTestMainThread = true;
#endif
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
        if (t == nullptr)
        {
            ADD_FAILURE() << "PostXferFabricTransport::tryCreate returned nullptr";
            return nullptr;
        }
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
    ASSERT_TRUE(waitUntil(
        [&]()
        {
            return t->getPeerState("peer_bad") == PeerFabricState::kFailed && state->activeVaReservations.load() == 0
                && state->activeMappedChunks.load() == 0 && state->activeHandles.load() == 0;
        }));
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    t->shutdown();
}

TEST_F(PostXferFabricFixture, BoundedShutdownDoesNotHangOnStalledImportAndReleasesExistingPeers)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL,
        /*workerShutdownTimeoutMs=*/40);
    ASSERT_NE(t, nullptr);

    // Run a prior Fabric submission so shutdown must also prove copy-stream quiescence.
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    auto st = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(st->release());

    ScopeExit unblockAndWaitWorker(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseImport.store(false);
            }
            state->cv.notify_all();
            // Always wait for actual worker-loop exit before TearDown frees gFake.
            if (t != nullptr)
            {
                t->shutdown();
                EXPECT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
            }
        });

    state->pauseImport.store(true);
    std::string const blob2 = makeBlob(1, {{0x50000000ULL, kGran}});
    std::vector<VramRegionMeta> const remoteRegs2{{0x50000000ULL, kGran, 0}};
    t->enqueueImportPeer("peer_hang", blob2, remoteRegs2);
    ASSERT_TRUE(waitUntil([&]() { return state->importEntered.load(); }));

    // Concurrent non-blocking quiescence query while shutdown detaches the stalled import worker must be race-free.
    std::atomic<bool> stopDrainQuery{false};
    std::thread drainPoller(
        [&]()
        {
            while (!stopDrainQuery.load(std::memory_order_acquire))
            {
                (void) t->checkShutdownQuiesced();
                std::this_thread::yield();
            }
        });
    ScopeExit joinPoller(
        [&]()
        {
            stopDrainQuery.store(true, std::memory_order_release);
            if (drainPoller.joinable())
            {
                drainPoller.join();
            }
        });

    auto const t0 = std::chrono::steady_clock::now();
    t->shutdown();
    auto const elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    stopDrainQuery.store(true, std::memory_order_release);
    drainPoller.join();

    EXPECT_LT(elapsedMs, 1000);
    EXPECT_TRUE(t->isShutdown());
    // Copy stream proven idle non-blockingly via shutdown fence despite detached import worker ->
    // peer1 released immediately while primary context stays retained until the detached worker exits.
    EXPECT_TRUE(t->isStreamDrained());
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->primaryCtxRetainCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 0);

    // Release the blocked import and verify the detached worker exits, frees its partial reservation,
    // and releases the retained primary context exactly once.
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->pauseImport.store(false);
    }
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
    t.reset();
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
}

TEST_F(PostXferFabricFixture, BoundedShutdownDoesNotHangOnStalledStreamSync)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL,
        /*workerShutdownTimeoutMs=*/40);
    ASSERT_NE(t, nullptr);

    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    auto st = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(st->release());

    ScopeExit unblockAndWaitWorker(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseStreamSync.store(false);
            }
            state->cv.notify_all();
            if (t != nullptr)
            {
                t->shutdown();
                EXPECT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
            }
        });

    // Keep eventQuerySteady=CUDA_ERROR_NOT_READY while the worker's stream sync is stalled so
    // the non-blocking shutdown fence also observes the stream still busy.
    state->eventQuerySteady.store(CUDA_ERROR_NOT_READY);
    state->pauseStreamSync.store(true);
    auto const t0 = std::chrono::steady_clock::now();
    t->shutdown();
    auto const elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(elapsedMs, 1000);
    EXPECT_TRUE(t->isShutdown());
    // Final stream drain timed out and shutdown fence is NOT_READY -> quiescence not claimed, mapping retained.
    EXPECT_FALSE(t->isStreamDrained());
    EXPECT_FALSE(t->checkShutdownQuiesced());
    EXPECT_GT(state->activeMappedChunks.load(), 0);

    // Unpause the stalled sync; detached worker completes drain, marks stream drained, and immediately
    // releases retained peer mappings, copy stream, and primary context before destructor runs.
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->pauseStreamSync.store(false);
    }
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
    EXPECT_TRUE(t->isStreamDrained());
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    EXPECT_EQ(state->streamDestroyCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
    t.reset();
    EXPECT_EQ(state->streamDestroyCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
}

TEST_F(PostXferFabricFixture, BoundedShutdownFenceReleasesPeersAndDefersStreamDestroyWhenSyncStalled)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL,
        /*workerShutdownTimeoutMs=*/80);
    ASSERT_NE(t, nullptr);

    ScopeExit unblockAndWaitWorker(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseStreamSync.store(false);
            }
            state->cv.notify_all();
            if (t != nullptr)
            {
                t->shutdown();
                EXPECT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
            }
        });

    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    // Trigger an async copy-stream drain and deterministically pause the worker inside
    // cuStreamSynchronize before shutdown starts so mActiveStreamSyncs is guaranteed > 0.
    state->pauseStreamSync.store(true);
    state->eventRecordResult.store(CUDA_ERROR_LAUNCH_FAILED);
    auto st = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st, nullptr);
    ASSERT_TRUE(waitUntil([&]() { return state->streamSyncEntered.load(); }, 2000));

    // Re-enable eventRecord with eventQuerySteady=CUDA_SUCCESS while the worker remains paused
    // inside cuStreamSynchronize. The non-blocking shutdown fence proves the stream idle
    // immediately, releasing mappings on shutdown while deferring copy-stream destruction and
    // primary-context release until the worker exits.
    state->eventRecordResult.store(CUDA_SUCCESS);
    state->eventQuerySteady.store(CUDA_SUCCESS);
    auto const t0 = std::chrono::steady_clock::now();
    t->shutdown();
    auto const elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(elapsedMs, 1000);
    EXPECT_TRUE(t->isShutdown());
    EXPECT_TRUE(t->isStreamDrained());
    EXPECT_TRUE(st->release());
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    EXPECT_EQ(state->streamDestroyCalls.load(), 0);

    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->pauseStreamSync.store(false);
    }
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
    EXPECT_EQ(state->streamDestroyCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
    t.reset();
    EXPECT_EQ(state->streamDestroyCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
}

TEST_F(PostXferFabricFixture, StalledImportWithInFlightWriteShutdownIsBoundedAndQuiescesNonBlockingly)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL,
        /*workerShutdownTimeoutMs=*/40);
    ASSERT_NE(t, nullptr);

    ScopeExit unblockAndWaitWorker(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseImport.store(false);
                state->pauseStreamSync.store(false);
            }
            state->cv.notify_all();
            if (t != nullptr)
            {
                t->shutdown();
                EXPECT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
            }
        });

    // Pause worker inside a peer import while one write is still in flight on the copy stream
    // and any cuStreamSynchronize call would block for 5 s.
    state->eventQuerySteady.store(CUDA_ERROR_NOT_READY);
    state->pauseStreamSync.store(true);
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    auto st = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->wait(0), TransferState::kIN_PROGRESS);

    state->pauseImport.store(true);
    std::string const blob2 = makeBlob(1, {{0x50000000ULL, kGran}});
    std::vector<VramRegionMeta> const remoteRegs2{{0x50000000ULL, kGran, 0}};
    t->enqueueImportPeer("peer_hang", blob2, remoteRegs2);
    ASSERT_TRUE(waitUntil([&]() { return state->importEntered.load(); }));

    // shutdown() must return within the bounded grace without running cuStreamSynchronize on caller thread.
    auto const t0 = std::chrono::steady_clock::now();
    t->shutdown();
    auto const elapsedMs
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(elapsedMs, 1000);
    EXPECT_EQ(state->streamSyncCalls.load(), 0);
    EXPECT_FALSE(t->checkShutdownQuiesced());
    EXPECT_FALSE(st->release());
    EXPECT_GT(state->activeMappedChunks.load(), 0);

    // Once the in-flight write completes while the import is STILL paused, the non-blocking
    // quiescence check immediately unmaps retained peer handles (before destructor runs) without
    // touching cuStreamSynchronize, while keeping the primary context retained until the detached
    // worker exits.
    state->eventQuerySteady.store(CUDA_SUCCESS);
    EXPECT_TRUE(t->checkShutdownQuiesced());
    EXPECT_TRUE(t->isStreamDrained());
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    EXPECT_EQ(state->streamDestroyCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 0);
    EXPECT_TRUE(st->release());
    EXPECT_EQ(state->streamSyncCalls.load(), 0);

    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->pauseImport.store(false);
        state->pauseStreamSync.store(false);
    }
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
    t.reset();
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    EXPECT_EQ(state->streamDestroyCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
}

TEST_F(PostXferFabricFixture, EventRecordFailureOverlappingImportPublishDoesNotDeadlock)
{
    auto runScenario = [&]()
    {
        auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL);
        ASSERT_NE(t, nullptr);

        ScopeExit cleanupHooks(
            [&]()
            {
                {
                    std::lock_guard<std::mutex> lk(state->mu);
                    state->pauseSetAccess.store(false);
                    state->eventRecordHook = nullptr;
                }
                state->cv.notify_all();
            });

        // Pause peer2 import right before publish (inside cuMemSetAccess).
        state->pauseSetAccess.store(true);
        state->setAccessEntered.store(false);
        state->setAccessReturned.store(false);
        state->importPublishLockEntered.store(false);
        std::string const blob2 = makeBlob(1, {{0x50000000ULL, kGran}});
        std::vector<VramRegionMeta> const remoteRegs2{{0x50000000ULL, kGran, 0}};
        t->enqueueImportPeer("peer2", blob2, remoteRegs2);
        ASSERT_TRUE(waitUntil([&]() { return state->setAccessEntered.load(); }));

        // Force trySubmitWrite's failing eventRecord to wake the worker and wait deterministically
        // until the worker has acquired mWorkerCtx->mutex and is about to take exclusive mStateMutex.
        bool publishHookObserved = false;
        {
            std::lock_guard<std::mutex> lk(state->mu);
            state->eventRecordHook = [&]() -> CUresult
            {
                {
                    std::lock_guard<std::mutex> inner(state->mu);
                    state->pauseSetAccess.store(false);
                }
                state->cv.notify_all();
                publishHookObserved = waitUntil(
                    [&]() { return state->importPublishLockEntered.load(std::memory_order_acquire); }, 2000);
                return CUDA_ERROR_LAUNCH_FAILED;
            };
        }

        TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
        TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
        auto status = t->trySubmitWrite("peer1", src, dst);
        ASSERT_TRUE(publishHookObserved) << "Worker did not reach contended import publish lock before eventRecord";
        ASSERT_NE(status, nullptr);
        ASSERT_TRUE(waitUntil([&]() { return t->getPeerState("peer2") == PeerFabricState::kPublished; }, 2000));
        EXPECT_TRUE(t->hasPeer("peer2"));

        {
            std::lock_guard<std::mutex> lk(state->mu);
            state->eventRecordHook = nullptr;
        }
        ASSERT_TRUE(waitUntil([&]() { return status->release(); }, 2000));
        t->shutdown();
    };

#if defined(__linux__)
    // Run the deadlock check inside an isolated child process forked before any threads exist,
    // so a regression can be killed cleanly on timeout without detaching threads over stack state.
    pid_t const pid = ::fork();
    ASSERT_GE(pid, 0);
    if (pid == 0)
    {
        runScenario();
        ::_exit(::testing::Test::HasFailure() ? 1 : 0);
    }
    int wstatus = 0;
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    pid_t waited = 0;
    while (std::chrono::steady_clock::now() < deadline)
    {
        waited = ::waitpid(pid, &wstatus, WNOHANG);
        if (waited != 0)
        {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (waited == 0)
    {
        ::kill(pid, SIGKILL);
        ::waitpid(pid, &wstatus, 0);
        FAIL() << "Deadlock detected between trySubmitWrite(requestAsyncDrain) and worker import publish";
    }
    ASSERT_EQ(waited, pid);
    EXPECT_TRUE(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
#else
    runScenario();
#endif
}

TEST_F(PostXferFabricFixture, NonVmmSourceFallsBackWhileSingleChunkVmmSucceeds)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL);
    ASSERT_NE(t, nullptr);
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
    ASSERT_NE(t, nullptr);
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
    ASSERT_NE(t, nullptr);
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};

    // Case 1: cuMemcpyBatchAsync fails, fence event query is instantaneously CUDA_SUCCESS -> safe NIXL fallback.
    state->batchCopyResult.store(CUDA_ERROR_INVALID_VALUE);
    state->eventRecordResult.store(CUDA_SUCCESS);
    state->eventQuerySteady.store(CUDA_SUCCESS);
    EXPECT_EQ(t->trySubmitWrite("peer1", src, dst), nullptr);
    EXPECT_EQ(t->getFallbackCount(), 1U);
    EXPECT_EQ(t->getSubmitCount(), 0U);

    // Case 2: cuMemcpyBatchAsync fails, stream still busy (NOT_READY) -> status stays kIN_PROGRESS
    // until the fence completes, then reports a quiescent kFAILURE (release() == true) so only
    // this request fails without triggering rank-wide agent recovery.
    state->eventQuerySteady.store(CUDA_ERROR_NOT_READY);
    auto stBusy = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(stBusy, nullptr);
    EXPECT_EQ(stBusy->wait(0), TransferState::kIN_PROGRESS);
    EXPECT_FALSE(stBusy->release());
    state->eventQuerySteady.store(CUDA_SUCCESS);
    EXPECT_EQ(stBusy->wait(1000), TransferState::kFAILURE);
    EXPECT_THAT(stBusy->getLastStatusStr(), HasSubstr("cuMemcpyBatchAsync"));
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

TEST_F(PostXferFabricFixture, UnresolvedReleaseAndOtherStatusesNeverBlockOnPausedBackgroundDrain)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL,
        /*workerShutdownTimeoutMs=*/40);
    ASSERT_NE(t, nullptr);
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};

    ScopeExit unblockAndWait(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseStreamSync.store(false);
            }
            state->cv.notify_all();
            if (t != nullptr)
            {
                t->shutdown();
                EXPECT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
            }
        });

    // Submit a healthy write before the paused background drain starts.
    auto healthySt = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(healthySt, nullptr);
    EXPECT_EQ(healthySt->wait(1000), TransferState::kSUCCESS);

    state->eventRecordResult.store(CUDA_ERROR_LAUNCH_FAILED);
    state->pauseStreamSync.store(true);
    state->streamSyncResult.store(CUDA_SUCCESS);

    auto const t0 = std::chrono::steady_clock::now();
    auto st = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->wait(0), TransferState::kFAILURE);
    ASSERT_TRUE(waitUntil([&]() { return state->streamSyncEntered.load(); }));

    // While background drain is paused in cuStreamSynchronize:
    // 1. release() of the unresolved status returns false immediately.
    // 2. release() of another completed status succeeds immediately (no mStreamMutex stall).
    // 3. another trySubmitWrite() succeeds immediately (no mStateMutex/mStreamMutex stall).
    EXPECT_FALSE(st->release());
    EXPECT_TRUE(healthySt->release());
    state->eventRecordResult.store(CUDA_SUCCESS);
    auto stConcurrent = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(stConcurrent, nullptr);
    EXPECT_EQ(stConcurrent->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(stConcurrent->release());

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
    ASSERT_NE(t, nullptr);
    state->observedTransport = t.get();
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

    // Pause streamSynchronize only once shutdown() has set mShutdown so pre-shutdown async retries don't pause.
    state->streamSyncEntered.store(false);
    state->pauseStreamSyncOnlyAfterShutdown.store(true);
    state->pauseStreamSync.store(true);
    std::thread shutdownThread([&]() { t->shutdown(); });
    ScopeExit joinShutdown(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseStreamSync.store(false);
                state->pauseStreamSyncOnlyAfterShutdown.store(false);
            }
            state->cv.notify_all();
            if (shutdownThread.joinable())
            {
                shutdownThread.join();
            }
            state->observedTransport = nullptr;
        });

    ASSERT_TRUE(waitUntil([&]() { return state->streamSyncEntered.load() && t->isShutdown(); }));
    EXPECT_FALSE(t->isStreamDrained());
    // release() MUST NOT treat the start of shutdown as proof of DMA completion.
    EXPECT_FALSE(st->release());

    // Resume shutdown with streamSynchronize still failing; also arm pauseStreamSync so any
    // caller-thread retry via cuStreamSynchronize would block for 5 s.
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->pauseStreamSync.store(false);
    }
    state->cv.notify_all();
    shutdownThread.join();
    EXPECT_TRUE(t->isShutdown());
    EXPECT_FALSE(t->isStreamDrained());
    int const syncCallsAfterWorkerExit = state->streamSyncCalls.load();
    state->pauseStreamSync.store(true);
    state->pauseStreamSyncOnlyAfterShutdown.store(false);
    EXPECT_FALSE(t->checkShutdownQuiesced());
    EXPECT_FALSE(st->release());
    EXPECT_EQ(state->streamSyncCalls.load(), syncCallsAfterWorkerExit);

    // Once eventRecord succeeds, the non-blocking shutdown fence proves quiescence without calling
    // cuStreamSynchronize on the caller thread, retiring st and immediately releasing retained
    // peer mappings, copy stream, and primary context before ~PostXferFabricTransport() runs.
    state->eventRecordResult.store(CUDA_SUCCESS);
    state->eventQuerySteady.store(CUDA_SUCCESS);
    EXPECT_TRUE(st->release());
    EXPECT_TRUE(t->isStreamDrained());
    EXPECT_EQ(state->streamSyncCalls.load(), syncCallsAfterWorkerExit);
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    EXPECT_EQ(state->streamDestroyCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
}

TEST_F(PostXferFabricFixture, PreShutdownDrainDoesNotMarkLaterWriteDrainedAfterShutdown)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL,
        /*workerShutdownTimeoutMs=*/40);
    ASSERT_NE(t, nullptr);

    ScopeExit unblockSync(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseStreamSyncPerCall.store(false);
                state->streamSyncReleasedCount.store(100);
            }
            state->cv.notify_all();
            if (t != nullptr)
            {
                t->shutdown();
                EXPECT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
            }
        });

    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};

    // Fail write #1's cuEventRecord so the worker starts an async drain and pauses inside sync #1 (seq=1).
    state->pauseStreamSyncPerCall.store(true);
    state->streamSyncReleasedCount.store(0);
    state->eventRecordResult.store(CUDA_ERROR_LAUNCH_FAILED);
    auto st1 = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st1, nullptr);
    ASSERT_TRUE(waitUntil([&]() { return state->streamSyncPausedCall.load() == 1; }));

    // Launch write #2 (seq=2) while sync #1 is paused, keeping write #2 in flight (NOT_READY).
    state->eventRecordResult.store(CUDA_SUCCESS);
    state->eventQuerySteady.store(CUDA_ERROR_NOT_READY);
    auto st2 = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st2, nullptr);
    EXPECT_EQ(st2->wait(0), TransferState::kIN_PROGRESS);

    // Call shutdown(): fences submissions and detaches the worker while sync #1 is still paused.
    t->shutdown();
    EXPECT_TRUE(t->isShutdown());
    EXPECT_FALSE(t->isStreamDrained());

    // Release ONLY sync #1 (which covers seq=1, NOT seq=2) and wait for the worker to enter sync #2.
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->streamSyncReleasedCount.store(1);
    }
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil([&]() { return state->streamSyncPausedCall.load() == 2; }));

    // Write #1 is proven drained (seq=1), but write #2 (seq=2) is still in flight: stream must NOT
    // be marked drained, write #2 must NOT release, and peer mappings must stay live.
    EXPECT_TRUE(st1->release());
    EXPECT_FALSE(t->isStreamDrained());
    EXPECT_FALSE(st2->release());
    EXPECT_GT(state->activeMappedChunks.load(), 0);

    // Release sync #2: now all launched batches through seq=2 are covered.
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->streamSyncReleasedCount.store(2);
    }
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
    EXPECT_TRUE(t->isStreamDrained());
    EXPECT_TRUE(st2->release());
    t.reset();
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
}

TEST_F(PostXferFabricFixture, PreShutdownDrainCoversShutdownWhenNoLaterWriteLaunched)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL,
        /*workerShutdownTimeoutMs=*/40);
    ASSERT_NE(t, nullptr);

    ScopeExit unblockSync(
        [&]()
        {
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseStreamSyncPerCall.store(false);
                state->streamSyncReleasedCount.store(100);
            }
            state->cv.notify_all();
            if (t != nullptr)
            {
                t->shutdown();
                EXPECT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
            }
        });

    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};

    state->pauseStreamSyncPerCall.store(true);
    state->streamSyncReleasedCount.store(0);
    state->eventRecordResult.store(CUDA_ERROR_LAUNCH_FAILED);
    auto st1 = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st1, nullptr);
    ASSERT_TRUE(waitUntil([&]() { return state->streamSyncPausedCall.load() == 1; }));

    // Shutdown with NO second write launched; keep fence NOT_READY so only sync #1 proves quiescence.
    state->eventQuerySteady.store(CUDA_ERROR_NOT_READY);
    t->shutdown();
    EXPECT_FALSE(t->isStreamDrained());

    // Releasing sync #1 alone suffices because mSubmitSeq == seqBefore == 1.
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->streamSyncReleasedCount.store(1);
    }
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil([&]() { return t->isWorkerExited(); }, 5000));
    EXPECT_TRUE(t->isStreamDrained());
    EXPECT_EQ(state->streamSyncCalls.load(), 1);
    EXPECT_TRUE(st1->release());
    t.reset();
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
}

TEST_F(PostXferFabricFixture, ForgetPeerRetainsMappingWhenContextBindOrStreamSyncFails)
{
    auto t = createReadyTransport();
    ASSERT_NE(t, nullptr);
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
    ASSERT_TRUE(waitUntil(
        [&]()
        {
            return t->pendingDetachedPeerCount() == 0 && state->activeMappedChunks.load() == 0
                && state->activeVaReservations.load() == 0 && state->activeHandles.load() == 0;
        }));
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    t->shutdown();
}

TEST_F(PostXferFabricFixture, TryCreateCleansUpResourcesAndReturnsNullOnConstructorOom)
{
#if !TLLM_POSTXFER_TEST_HAS_OOM_INJECTOR
    GTEST_SKIP() << "OOM operator new fault injection disabled under sanitizer/non-Linux build";
#else
    for (int failAt = 1; failAt <= 6; ++failAt)
    {
        state->primaryCtxRetainCalls.store(0);
        state->primaryCtxReleaseCalls.store(0);
        state->streamCreateCalls.store(0);
        state->streamDestroyCalls.store(0);
        state->activeEvents.store(0);
        {
            std::lock_guard<std::mutex> lk(state->mu);
            state->afterEventCreateHook = [failAt]() { tFailAllocCountdown = failAt; };
        }
        ScopeExit resetOom(
            [&]()
            {
                tFailAllocCountdown = 0;
                std::lock_guard<std::mutex> lk(state->mu);
                state->afterEventCreateHook = nullptr;
            });

        auto t = PostXferFabricTransport::tryCreate("agent_oom", 0, &ops);
        tFailAllocCountdown = 0;
        ASSERT_EQ(t, nullptr) << "Expected tryCreate() to return nullptr when allocation #" << failAt << " fails";
        EXPECT_EQ(state->streamCreateCalls.load(), 1);
        EXPECT_EQ(state->streamDestroyCalls.load(), 1);
        EXPECT_EQ(state->primaryCtxRetainCalls.load(), 1);
        EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
        EXPECT_EQ(state->activeEvents.load(), 0);
    }
#endif
}

TEST_F(PostXferFabricFixture, InPlaceRetiredPeerWakesIdleReaperRespectsSeqAndSurvivesCtxBindFailure)
{
#if !TLLM_POSTXFER_TEST_HAS_OOM_INJECTOR
    GTEST_SKIP() << "OOM operator new fault injection disabled under sanitizer/non-Linux build";
#else
    ScopeExit resetFaults(
        [&]()
        {
            tFailAllAllocs = false;
            tFailAllocCountdown = 0;
            gFailAllocsOnWorkerThread.store(false, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->pauseStreamSyncPerCall.store(false);
                state->streamSyncReleasedCount.store(100);
                state->streamSyncResultHook = nullptr;
            }
            state->failCtxSet.store(false);
            state->cv.notify_all();
        });

    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL);
    ASSERT_NE(t, nullptr);

    // Part A: With an idle worker and NO subsequent import or write, OOM during forgetPeer retires
    // peer1 in place, wakes the idle worker, and reclaims peer1 even while worker allocations fail.
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst1{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    auto st1 = t->trySubmitWrite("peer1", src, dst1);
    ASSERT_NE(st1, nullptr);
    EXPECT_EQ(st1->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(st1->release());

    std::string const peer1Name{"peer1"};
    gFailAllocsOnWorkerThread.store(true, std::memory_order_release);
    tFailAllAllocs = true;
    t->forgetPeer(peer1Name);
    tFailAllAllocs = false;
    EXPECT_FALSE(t->hasPeer("peer1"));
    EXPECT_EQ(t->pendingDetachedPeerCount(), 0U);
    ASSERT_TRUE(waitUntil(
        [&]()
        {
            return state->activeMappedChunks.load() == 0 && state->activeVaReservations.load() == 0
                && state->activeHandles.load() == 0;
        }));
    gFailAllocsOnWorkerThread.store(false, std::memory_order_release);

    // Part B: Sequence-gated retired-in-place reap: sync #1 covers peerA (seq 2) ONLY; peerB accepts
    // write (seq 3) and retires in place during sync #1 and must NOT be unmapped until sync #2 finishes.
    std::string const blobA = makeBlob(1, {{0x50000000ULL, kGran}});
    std::string const blobB = makeBlob(1, {{0x60000000ULL, kGran}});
    t->enqueueImportPeer("peerA", blobA, {{0x50000000ULL, kGran, 0}});
    ASSERT_TRUE(waitUntil([&]() { return t->hasPeer("peerA"); }));
    std::uint64_t peerAVa = 0;
    {
        std::lock_guard<std::mutex> lk(state->mu);
        ASSERT_FALSE(state->reservedVas.empty());
        peerAVa = state->reservedVas.back();
    }
    t->enqueueImportPeer("peerB", blobB, {{0x60000000ULL, kGran, 0}});
    ASSERT_TRUE(waitUntil([&]() { return t->hasPeer("peerB"); }));
    std::uint64_t peerBVa = 0;
    {
        std::lock_guard<std::mutex> lk(state->mu);
        ASSERT_FALSE(state->reservedVas.empty());
        peerBVa = state->reservedVas.back();
    }
    ASSERT_NE(peerAVa, peerBVa);
    EXPECT_EQ(state->activeMappedChunks.load(), 2);

    TransferDescs dstA{MemoryType::kVRAM, {MemoryDesc{0x50000000ULL, 4096, 1}}};
    TransferDescs dstB{MemoryType::kVRAM, {MemoryDesc{0x60000000ULL, 4096, 1}}};
    auto stA = t->trySubmitWrite("peerA", src, dstA);
    ASSERT_NE(stA, nullptr);
    EXPECT_EQ(stA->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(stA->release());

    std::string const peerAName{"peerA"};
    std::string const peerBName{"peerB"};
    int const syncsBeforeB = state->streamSyncCalls.load();
    state->pauseStreamSyncPerCall.store(true);
    state->streamSyncReleasedCount.store(syncsBeforeB);
    tFailAllAllocs = true;
    t->forgetPeer(peerAName);
    tFailAllAllocs = false;
    ASSERT_TRUE(waitUntil([&]() { return state->streamSyncPausedCall.load() == syncsBeforeB + 1; }));

    // While sync covering peerA is paused, submit a new write to peerB and retire peerB in place.
    auto stB = t->trySubmitWrite("peerB", src, dstB);
    ASSERT_NE(stB, nullptr);
    tFailAllAllocs = true;
    t->forgetPeer(peerBName);
    tFailAllAllocs = false;

    // Release ONLY peerA's drain; peerA unmaps (activeMappedChunks 2 -> 1), while peerB stays mapped
    // until peerB's drain (syncsBeforeB + 2) finishes.
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->streamSyncReleasedCount.store(syncsBeforeB + 1);
    }
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil([&]()
        { return state->activeMappedChunks.load() == 1 && state->streamSyncPausedCall.load() == syncsBeforeB + 2; }));
    EXPECT_EQ(state->activeMappedChunks.load(), 1);
    EXPECT_EQ(state->activeVaReservations.load(), 1);
    EXPECT_EQ(state->activeHandles.load(), 1);
    {
        std::lock_guard<std::mutex> lk(state->mu);
        EXPECT_TRUE(state->hasUnmappedVa(peerAVa));
        EXPECT_FALSE(state->hasUnmappedVa(peerBVa));
    }

    // Part C: Context bind failure right after peerB's drain succeeds must keep peerB owned in mPeers
    // until context bind recovers, then free all remaining reservations and handles.
    int const ctxFailsBeforeC = state->ctxSetFailCalls.load();
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->streamSyncResultHook = [&](int) -> CUresult
        {
            state->failCtxSet.store(true);
            return CUDA_SUCCESS;
        };
        state->streamSyncReleasedCount.store(syncsBeforeB + 2);
    }
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil([&]() { return state->ctxSetFailCalls.load() >= ctxFailsBeforeC + 2; }));
    EXPECT_EQ(state->activeMappedChunks.load(), 1);
    EXPECT_EQ(state->activeVaReservations.load(), 1);
    EXPECT_EQ(state->activeHandles.load(), 1);

    // Restore context bind; reaper retries and frees peerB cleanly.
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->streamSyncResultHook = nullptr;
        state->pauseStreamSyncPerCall.store(false);
    }
    state->failCtxSet.store(false);
    state->cv.notify_all();
    ASSERT_TRUE(waitUntil(
        [&]()
        {
            return state->activeMappedChunks.load() == 0 && state->activeVaReservations.load() == 0
                && state->activeHandles.load() == 0;
        }));
    {
        std::lock_guard<std::mutex> lk(state->mu);
        EXPECT_TRUE(state->hasUnmappedVa(peerBVa));
    }
    EXPECT_TRUE(stB->release());
    t->shutdown();
#endif
}

TEST_F(PostXferFabricFixture, RegisteredBoundsUpdateInPlaceWithoutReimport)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL);
    ASSERT_NE(t, nullptr);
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

    TransferDescs dstIn{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    auto stIn = t->trySubmitWrite("peer1", src, dstIn);
    ASSERT_NE(stIn, nullptr);
    EXPECT_EQ(stIn->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(stIn->release());
    EXPECT_EQ(t->getSubmitCount(), 1U);
    t->shutdown();
}

TEST_F(PostXferFabricFixture, TryCreateReleasesPrimaryCtxWhenWorkerStartThrows)
{
    state->failWorkerStart.store(true);
    auto t = PostXferFabricTransport::tryCreate("agent0", 0, &ops);
    EXPECT_EQ(t, nullptr);
    EXPECT_EQ(state->primaryCtxRetainCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
    EXPECT_EQ(state->streamDestroyCalls.load(), 1);
    EXPECT_EQ(state->activeEvents.load(), 0);
}

TEST_F(PostXferFabricFixture, TrySubmitWriteDestroysEventAndFallsBackWhenEventTrackingOoms)
{
#if !TLLM_POSTXFER_TEST_HAS_OOM_INJECTOR
    GTEST_SKIP() << "OOM fault injector disabled under sanitizers or non-Linux";
#else
    ScopeExit resetOom(
        [&]()
        {
            tFailAllAllocs = false;
            std::lock_guard<std::mutex> lk(state->mu);
            state->afterEventCreateHook = nullptr;
        });

    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL);
    ASSERT_NE(t, nullptr);
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};

    // Keep 512 writes in flight so mAllEvents reaches its initial reserved capacity (kMaxPoolEvents + 1 = 513).
    state->eventQuerySteady.store(CUDA_ERROR_NOT_READY);
    std::vector<std::unique_ptr<TransferStatus>> inFlight;
    inFlight.reserve(512);
    for (int i = 0; i < 512; ++i)
    {
        auto st = t->trySubmitWrite("peer1", src, dst);
        ASSERT_NE(st, nullptr);
        inFlight.push_back(std::move(st));
    }
    int const eventsBeforeOom = state->activeEvents.load();
    EXPECT_EQ(eventsBeforeOom, 513);

    // Next submit creates a brand-new event and forces mAllEvents.push_back(ev) to reallocate and throw.
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->afterEventCreateHook = []() { tFailAllAllocs = true; };
    }
    auto oomSt = t->trySubmitWrite("peer1", src, dst);
    tFailAllAllocs = false;
    {
        std::lock_guard<std::mutex> lk(state->mu);
        state->afterEventCreateHook = nullptr;
    }
    EXPECT_EQ(oomSt, nullptr);
    EXPECT_EQ(t->getFallbackCount(), 1U);
    EXPECT_EQ(state->activeEvents.load(), eventsBeforeOom);

    state->eventQuerySteady.store(CUDA_SUCCESS);
    for (auto& st : inFlight)
    {
        EXPECT_EQ(st->wait(1000), TransferState::kSUCCESS);
        EXPECT_TRUE(st->release());
    }
    t->shutdown();
    t.reset();
    EXPECT_EQ(state->activeEvents.load(), 0);
#endif
}

TEST_F(PostXferFabricFixture, RegisterLocalRegionsAndEnqueueImportPeerSurviveOomWithoutStuckOrStaleState)
{
#if !TLLM_POSTXFER_TEST_HAS_OOM_INJECTOR
    GTEST_SKIP() << "OOM fault injector disabled under sanitizers or non-Linux";
#else
    ScopeExit resetOom(
        []()
        {
            tFailAllAllocs = false;
            tFailAllocCountdown = 0;
        });

    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL);
    ASSERT_NE(t, nullptr);

    // Part 1: registerLocalRegions OOM fails closed to NIXL without throwing; retry registers cleanly.
    constexpr std::uint64_t kNewSrcBase = 0x20000000ULL;
    state->vmmBases.insert(kNewSrcBase);
    state->addrRangeSizes[kNewSrcBase] = kGran;
    VramRegionMap const newSrcRegs{{kNewSrcBase, {kGran, 0}}};
    tFailAllAllocs = true;
    EXPECT_NO_THROW(t->registerLocalRegions(newSrcRegs));
    tFailAllAllocs = false;

    TransferDescs newSrc{MemoryType::kVRAM, {MemoryDesc{kNewSrcBase, 4096, 0}}};
    TransferDescs dst1{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    EXPECT_EQ(t->trySubmitWrite("peer1", newSrc, dst1), nullptr);

    t->registerLocalRegions(newSrcRegs);
    auto stNewSrc = t->trySubmitWrite("peer1", newSrc, dst1);
    ASSERT_NE(stNewSrc, nullptr);
    EXPECT_EQ(stNewSrc->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(stNewSrc->release());

    // Part 2: enqueueImportPeer OOM at every allocation site (including importQueue.push_back) must
    // NOT strand meta in kImporting; retrying the exact same descriptor must publish cleanly.
    std::string const blob2 = makeBlob(1, {{0x50000000ULL, kGran}});
    std::vector<VramRegionMeta> const regs2{{0x50000000ULL, kGran, 0}};
    int freshOomCount = 0;
    for (int failAt = 1; failAt <= 16; ++failAt)
    {
        std::string const peerName = "peer_oom_" + std::to_string(failAt);
        tFailAllocCountdown = failAt;
        EXPECT_NO_THROW(t->enqueueImportPeer(peerName, blob2, regs2));
        tFailAllocCountdown = 0;
        if (t->getPeerState(peerName) == PeerFabricState::kNone)
        {
            ++freshOomCount;
            // Retry with the exact same blob & registered regions must NOT be deduplicated away.
            t->enqueueImportPeer(peerName, blob2, regs2);
            ASSERT_TRUE(waitUntil([&]() { return t->hasPeer(peerName); }));
            t->forgetPeer(peerName);
        }
        else
        {
            ASSERT_TRUE(waitUntil([&]() { return t->hasPeer(peerName); }));
            t->forgetPeer(peerName);
            break;
        }
    }
    EXPECT_GT(freshOomCount, 0);

    // Part 3: enqueueImportPeer OOM when reloading an already-published peer with a new blob must
    // detach the stale mapping (fail closed to NIXL) and allow the identical retry to publish.
    std::string const peer2Name{"peer2"};
    t->enqueueImportPeer(peer2Name, blob2, regs2);
    ASSERT_TRUE(waitUntil([&]() { return t->hasPeer(peer2Name); }));
    std::string const blob2Reload = makeBlob(1, {{0x60000000ULL, kGran}});
    std::vector<VramRegionMeta> const regs2Reload{{0x60000000ULL, kGran, 0}};
    int reloadOomCount = 0;
    for (int failAt = 1; failAt <= 16; ++failAt)
    {
        if (!t->hasPeer(peer2Name))
        {
            t->enqueueImportPeer(peer2Name, blob2, regs2);
            ASSERT_TRUE(waitUntil([&]() { return t->hasPeer(peer2Name); }));
        }
        tFailAllocCountdown = failAt;
        EXPECT_NO_THROW(t->enqueueImportPeer(peer2Name, blob2Reload, regs2Reload));
        tFailAllocCountdown = 0;
        if (t->getPeerState(peer2Name) == PeerFabricState::kNone)
        {
            ++reloadOomCount;
            EXPECT_FALSE(t->hasPeer(peer2Name));
        }
        else
        {
            ASSERT_TRUE(waitUntil([&]() { return t->hasPeer(peer2Name); }));
            break;
        }
    }
    EXPECT_GT(reloadOomCount, 0);
    TransferDescs dst2Reload{MemoryType::kVRAM, {MemoryDesc{0x60000000ULL, 4096, 1}}};
    auto stReload = t->trySubmitWrite(peer2Name, newSrc, dst2Reload);
    ASSERT_NE(stReload, nullptr);
    EXPECT_EQ(stReload->wait(1000), TransferState::kSUCCESS);
    EXPECT_TRUE(stReload->release());

    t->shutdown();
#endif
}

TEST_F(PostXferFabricFixture, EventTrackedReleaseAfterUnquiescedShutdownReleasesPeerMappingsImmediately)
{
    auto t = createReadyTransport(/*srcVmmBase=*/0x10000000ULL, /*dstBase=*/0x40000000ULL,
        /*workerShutdownTimeoutMs=*/40);
    ASSERT_NE(t, nullptr);

    static_assert(noexcept(t->registerLocalRegions(std::declval<VramRegionMap const&>())));
    static_assert(noexcept(t->deregisterLocalRegions(std::declval<std::vector<std::uint64_t> const&>())));
    static_assert(noexcept(t->enqueueImportPeer(std::declval<std::string const&>(), std::declval<std::string const&>(),
        std::declval<std::vector<VramRegionMeta> const&>())));
    static_assert(noexcept(t->forgetPeer(std::declval<std::string const&>())));

    state->eventQuerySteady.store(CUDA_ERROR_NOT_READY);
    state->streamSyncResult.store(CUDA_ERROR_UNKNOWN);
    TransferDescs src{MemoryType::kVRAM, {MemoryDesc{0x10000000ULL, 4096, 0}}};
    TransferDescs dst{MemoryType::kVRAM, {MemoryDesc{0x40000000ULL, 4096, 1}}};
    auto st = t->trySubmitWrite("peer1", src, dst);
    ASSERT_NE(st, nullptr);
    EXPECT_EQ(st->wait(0), TransferState::kIN_PROGRESS);

    // shutdown() completes worker exit, but copy-stream drain and shutdown fence both report not ready ->
    // peer1 mappings remain retained.
    t->shutdown();
    ASSERT_TRUE(t->isWorkerExited());
    EXPECT_FALSE(t->isStreamDrained());
    EXPECT_GT(state->activeMappedChunks.load(), 0);
    EXPECT_FALSE(st->release());

    // Once the copy stream finishes, calling st->release() directly (without a separate
    // checkShutdownQuiesced() call) must prove quiescence and immediately unmap peer1 before t.reset().
    state->eventQuerySteady.store(CUDA_SUCCESS);
    EXPECT_TRUE(st->release());
    EXPECT_TRUE(t->isStreamDrained());
    EXPECT_EQ(state->activeMappedChunks.load(), 0);
    EXPECT_EQ(state->activeVaReservations.load(), 0);
    EXPECT_EQ(state->activeHandles.load(), 0);
    EXPECT_EQ(state->streamDestroyCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
    t.reset();
    EXPECT_EQ(state->streamDestroyCalls.load(), 1);
    EXPECT_EQ(state->primaryCtxReleaseCalls.load(), 1);
}

} // namespace
