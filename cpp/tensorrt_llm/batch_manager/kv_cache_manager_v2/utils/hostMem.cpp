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

#include "kv_cache_manager_v2/utils/hostMem.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/utils/math.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/runtime/moeLoadBalancer/topologyDetector.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <exception>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/utsname.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

// ---------------------------------------------------------------------------
// Low-level helpers
// ---------------------------------------------------------------------------

MemAddress hostMmap(size_t size)
{
    // MAP_NORESERVE: the mapping is a reservation sized to an upper bound, and
    // only a prefix of it is ever committed. Without it a strict-overcommit
    // system charges the whole range against swap and refuses the mapping.
    void* ptr = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (ptr == MAP_FAILED || ptr == nullptr)
    {
        throw HostOOMError(std::string("mmap failed: ") + std::strerror(errno));
    }
    return reinterpret_cast<MemAddress>(ptr);
}

void hostMunmap(MemAddress ptr, size_t size) noexcept
{
    int ret = ::munmap(reinterpret_cast<void*>(ptr), size);
    if (ret != 0)
    {
        std::fprintf(stderr, "munmap failed with errno %d\n", errno);
    }
}

void resizeFile(int fd, size_t newSize)
{
    off_t oldSize = ::lseek(fd, 0, SEEK_END);
    if (static_cast<size_t>(oldSize) < newSize)
    {
        int ret = ::posix_fallocate(fd, oldSize, static_cast<off_t>(newSize - oldSize));
        if (ret != 0)
        {
            throw DiskOOMError("posix_fallocate failed: " + std::string(std::strerror(ret)));
        }
    }
    else if (static_cast<size_t>(oldSize) > newSize)
    {
        if (::ftruncate(fd, static_cast<off_t>(newSize)) != 0)
        {
            throw DiskOOMError("ftruncate failed: " + std::string(std::strerror(errno)));
        }
    }
}

bool hostUseThp(bool requested)
{
    // TLLM_KV_CACHE_MANAGER_V2_THP: unset leaves the choice to the range, "1" enables huge pages for
    // every range, anything else disables them for every range.
    char const* value = std::getenv("TLLM_KV_CACHE_MANAGER_V2_THP");
    if (value == nullptr)
    {
        return requested;
    }
    bool const enabled = std::string_view(value) == "1";
    if (requested && !enabled)
    {
        TLLM_LOG_WARNING(
            "KVCM2 host tier: TLLM_KV_CACHE_MANAGER_V2_THP=%s disables transparent huge pages for a range that asked "
            "for them",
            value);
    }
    return enabled;
}

size_t hostTotalMemory()
{
    long const pages = ::sysconf(_SC_PHYS_PAGES);
    long const pageSize = ::sysconf(_SC_PAGE_SIZE);
    TLLM_CHECK_WITH_INFO(pages > 0 && pageSize > 0, "Could not determine host memory size");
    return static_cast<size_t>(pages) * static_cast<size_t>(pageSize);
}

void hostMadvisePageMode(MemAddress ptr, size_t size, bool useThp, HostMadviseFn madviseFn) noexcept
{
    HostMadviseFn const fn = madviseFn != nullptr ? madviseFn : ::madvise;
    int const advice = useThp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE;
    if (fn(reinterpret_cast<void*>(ptr), size, advice) != 0)
    {
        std::fprintf(stderr, "madvise failed with errno %d\n", errno);
    }
}

void hostPrefaultChunk(MemAddress ptr, size_t size, HostMadviseFn madviseFn, HostMemsetFn memsetFn)
{
    HostMadviseFn const advise = madviseFn != nullptr ? madviseFn : ::madvise;
    HostMemsetFn const touch = memsetFn != nullptr ? memsetFn : ::memset;
#ifdef MADV_POPULATE_WRITE
    if (advise(reinterpret_cast<void*>(ptr), size, MADV_POPULATE_WRITE) == 0)
    {
        return;
    }

    int const errorCode = errno;
    if (errorCode == EINVAL || errorCode == ENOSYS)
    {
        touch(reinterpret_cast<void*>(ptr), 0, size);
        return;
    }
    if (errorCode == ENOMEM)
    {
        throw HostOOMError("madvise(MADV_POPULATE_WRITE) failed: " + std::string(std::strerror(errorCode)));
    }
    throw std::system_error(errorCode, std::generic_category(), "madvise(MADV_POPULATE_WRITE) failed");
#else
    // MADV_POPULATE_WRITE requires glibc >= 2.34 / Linux >= 5.14 headers and is not defined in
    // older build environments (e.g. Rocky8 package-sanity images). Fall back to explicitly
    // touching the pages to force population, matching the EINVAL/ENOSYS runtime path above.
    (void) advise;
    touch(reinterpret_cast<void*>(ptr), 0, size);
#endif
}

// ---------------------------------------------------------------------------
// HostMem implementation
// ---------------------------------------------------------------------------

namespace
{

//! Threads that populate the initial fill alongside the one committing it.
//! Populating scales with threads until the kernel's page allocator saturates.
constexpr int kInitialFillHelpers = 7;

} // namespace

//! Steps the backing to its target, publishing the watermark after each step.
//!
//! With `helperCount` > 0 the range is opened up front and that many threads
//! populate it step by step ahead of the commits. Populating in parallel slows
//! everything else in the process, so only the initial fill, which runs before
//! serving, uses helpers. Until it ends, a reader that skips waitUsable() reads
//! zeros past the watermark instead of faulting.
//!
//! A step is populated by whichever thread claims it first, and one a helper has
//! claimed is committed only once that helper is done with it; a helper that
//! fails hands its step back. Where MADV_POPULATE_WRITE is unavailable populating
//! means zeroing, which must not reach a step already handed out.
void HostMem::fillToTarget(int helperCount)
{
    enum StepState : uint8_t
    {
        kPending,
        kClaimed,
        kPopulated
    };

    size_t const begin = mBacking.committedSize();
    size_t const target = mBacking.targetSize();
    size_t const chunk = HostMemBacking::commitChunkSize();
    // Only a grow is populated ahead: a shrink releases pages rather than taking
    // them, and a single-step range has nothing to overlap with.
    bool const useHelpers = helperCount > 0 && target > begin && target - begin > chunk;
    size_t const firstChunk = begin / chunk;
    // One entry per step, indexed by its chunk relative to firstChunk.
    std::vector<std::atomic<uint8_t>> stepStates(useHelpers ? divUp(target, chunk) - firstChunk : 0);
    auto const stepRange = [&](size_t step)
    {
        size_t const chunkIndex = firstChunk + step;
        return std::pair{std::max(chunkIndex * chunk, begin), std::min((chunkIndex + 1) * chunk, target)};
    };
    std::atomic<size_t> nextHelperStep{0};
    // Declared after what they use: destruction stops and joins them on every
    // way out of this function.
    std::vector<std::jthread> helpers;
    if (useHelpers)
    {
        mBacking.open(begin, target - begin);
        try
        {
            for (int i = 0; i < helperCount; ++i)
            {
                helpers.emplace_back(
                    [this, &stepStates, &stepRange, &nextHelperStep](std::stop_token stop)
                    {
                        try
                        {
                            TLLM_CUDA_CHECK(cudaSetDevice(mDevice));
                            runtime::TopologyDetector::getInstance().bindThreadByCurrentGpu();
                            for (size_t step;
                                 !stop.stop_requested() && (step = nextHelperStep.fetch_add(1)) < stepStates.size();)
                            {
                                auto& state = stepStates[step];
                                uint8_t expected = kPending;
                                if (!state.compare_exchange_strong(expected, kClaimed, std::memory_order_relaxed))
                                {
                                    continue;
                                }
                                auto const [stepBegin, stepEnd] = stepRange(step);
                                try
                                {
                                    mBacking.populate(stepBegin, stepEnd - stepBegin);
                                }
                                catch (...)
                                {
                                    // Handed back for the committing thread to populate.
                                    state.store(kPending, std::memory_order_release);
                                    state.notify_all();
                                    throw;
                                }
                                state.store(kPopulated, std::memory_order_release);
                                state.notify_all();
                            }
                        }
                        catch (...)
                        {
                            // The committing thread populates whatever a helper
                            // leaves, and reports any failure itself.
                        }
                    });
            }
        }
        catch (std::system_error const&)
        {
            // Out of threads: those running and the committing thread cover the range.
        }
    }

    // Whether a helper populated the step; if not, this thread now owns it.
    auto const claimOrAwaitStep = [&](size_t step)
    {
        auto& state = stepStates[step];
        for (;;)
        {
            uint8_t seen = kPending;
            if (state.compare_exchange_strong(seen, kClaimed, std::memory_order_acquire))
            {
                return false;
            }
            if (seen == kPopulated)
            {
                return true;
            }
            state.wait(kClaimed, std::memory_order_acquire);
        }
    };

    while (mBacking.committedSize() != mBacking.targetSize())
    {
        bool const populated = useHelpers && claimOrAwaitStep(mBacking.committedSize() / chunk - firstChunk);
        // Clamped because a shrink's steps report a registered end that is still
        // above the target; the watermark must never run ahead of it.
        mUsable.store(std::min(mBacking.resizeStep(populated), mBacking.targetSize()), std::memory_order_release);
        mUsable.notify_all();
    }
    // The target rather than the registered end, which trails it by whatever
    // does not fill a whole register unit. No consumer can use a remainder
    // smaller than that, and publishing the shorter value would hang a wait for
    // the whole range.
    //
    // Checked rather than assumed: a larger gap publishes memory the GPU cannot
    // reach, and nothing notices until a copy fails far from here.
    TLLM_CHECK_WITH_INFO(mBacking.targetSize() - mBacking.registeredSize() < mBacking.registerUnit(),
        "HostMem: %zu of %zu bytes unregistered at the target, which is a whole register unit of %zu or more",
        mBacking.targetSize() - mBacking.registeredSize(), mBacking.targetSize(), mBacking.registerUnit());
    mUsable.store(mBacking.targetSize(), std::memory_order_release);
    mUsable.notify_all();
}

void HostMem::startFill(int helperCount)
{
    mFillWorker = std::thread(
        [this, helperCount]
        {
            // A new thread starts on device 0 whatever the creator selected, and
            // registration needs a context on the right one. Selecting it here
            // also gives bindThreadByCurrentGpu the right GPU to bind to, which
            // keeps the prefault writes on the node that holds the pages.
            try
            {
                TLLM_CUDA_CHECK(cudaSetDevice(mDevice));
                // Registering host memory would invalidate a CUDA graph capture
                // running on any other thread; relaxed mode exempts this one.
                // Safe because it only registers above the watermark, which no
                // consumer may touch.
                cudaStreamCaptureMode captureMode = cudaStreamCaptureModeRelaxed;
                TLLM_CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&captureMode));
                runtime::TopologyDetector::getInstance().bindThreadByCurrentGpu();
                fillToTarget(helperCount);
            }
            catch (...)
            {
                if (helperCount > 0)
                {
                    // Helpers may have populated past the failed step, which
                    // released only its own range.
                    size_t const committed = mBacking.committedSize();
                    mBacking.discardUncommitted(committed, mBacking.targetSize() - committed);
                }
                // Stored before the sentinel: a waiter that observes the
                // sentinel through an acquire load is guaranteed to see it.
                mFillFailure = std::current_exception();
                mUsable.store(kFillFailed, std::memory_order_release);
                mUsable.notify_all();
            }
        });
}

void HostMem::joinFill() noexcept
{
    if (mFillWorker.joinable())
    {
        mFillWorker.join();
    }
}

void HostMem::waitUsable(size_t endOffset) const
{
    if (endOffset == 0)
    {
        return;
    }
    TLLM_CHECK_DEBUG(endOffset <= mSize);

    size_t current = mUsable.load(std::memory_order_acquire);
    while (current < endOffset)
    {
        mUsable.wait(current, std::memory_order_acquire);
        current = mUsable.load(std::memory_order_acquire);
    }
    if (current == kFillFailed)
    {
        std::rethrow_exception(mFillFailure);
    }
}

HostMem::HostMem(size_t vmSize, size_t initialSize, HostMemBackingOptions const& options, bool waitForFill)
    : mBacking(vmSize, options)
    , mWaitForFill(waitForFill)
{
    TLLM_CUDA_CHECK(cudaGetDevice(&mDevice));
    if (vmSize == 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(
        initialSize <= vmSize, "HostMem initial size %zu exceeds reserved size %zu", initialSize, vmSize);
    size_t const granularity = mBacking.commitGranularity();
    TLLM_CHECK_WITH_INFO(initialSize % granularity == 0,
        "HostMem size %zu is not a multiple of the commit granularity %zu", initialSize, granularity);

    try
    {
        mVmSize = mBacking.reservedSize();
        mSize = initialSize;
        mAddr = mBacking.address();
        mBacking.setTargetSize(mSize);
        startFill(kInitialFillHelpers);
        if (mWaitForFill)
        {
            waitUsable(mSize);
        }
    }
    catch (...)
    {
        joinFill();
        mBacking.destroy();
        mAddr = 0;
        mSize = 0;
        mVmSize = 0;
        throw;
    }
}

HostMem::~HostMem()
{
    // Joined outside the poison guard: once KVCM2 is poisoned the guard skips destroy(), and a
    // joinable mFillWorker would then terminate the process when the member is destroyed.
    joinFill();
    // Guarded so a failure here reaches the latch rather than escaping a destructor. Whether the
    // range itself survives a poisoned teardown is the backing's decision, not this one: its
    // destructor runs with the member whether or not the guard skipped the call above.
    KVCM2_POISON_ON_EXCEPT([this]() { destroy(); });
}

void HostMem::destroy()
{
    joinFill();
    // Tearing down with a waiter outstanding is a caller error; the sentinel makes it one
    // that reports itself rather than blocking forever on a watermark that never rises.
    //
    // Set before the sentinel and kept afterwards: waitUsable() reads it only once it has
    // observed the sentinel through an acquire load, and rethrowing a null is undefined. A
    // fill that already failed keeps its own exception, which says more than this one.
    if (mFillFailure == nullptr)
    {
        mFillFailure = std::make_exception_ptr(LogicError("HostMem was destroyed while a wait on it was outstanding"));
    }
    // Published before the mapping goes: a watermark left standing names memory that is
    // already gone, and a reader taking it at its word faults.
    mUsable.store(kFillFailed, std::memory_order_release);
    mUsable.notify_all();
    mBacking.destroy();
    mAddr = 0;
    mSize = 0;
    mVmSize = 0;
}

size_t HostMem::committedBytes() const noexcept
{
    size_t const logicalSize = std::min(mVmSize, std::max(mSize, mBacking.targetSize()));
    if (mAddr == 0 || logicalSize == 0)
    {
        return 0;
    }
    long const rawPageSize = ::sysconf(_SC_PAGESIZE);
    if (rawPageSize <= 0)
    {
        return 0;
    }
    size_t const pageSize = static_cast<size_t>(rawPageSize);
    size_t const rangeEnd = roundUp(logicalSize, pageSize);
#if defined(__APPLE__)
    using MincoreVecElem = char;
#else
    using MincoreVecElem = unsigned char;
#endif
    constexpr size_t kBatchPages = 4096;
    std::array<MincoreVecElem, kBatchPages> vec{};
    size_t const batchBytes = kBatchPages * pageSize;
    size_t residentPages = 0;
    for (size_t offset = 0; offset < rangeEnd; offset += batchBytes)
    {
        size_t const chunkBytes = std::min(batchBytes, rangeEnd - offset);
        size_t const numPages = chunkBytes / pageSize;
        int rc = -1;
        for (int attempt = 0; attempt < 3; ++attempt)
        {
            rc = ::mincore(reinterpret_cast<void*>(mAddr + offset), chunkBytes, vec.data());
            if (rc == 0 || errno != EAGAIN)
            {
                break;
            }
            std::this_thread::yield();
        }
        if (rc == 0)
        {
            for (size_t i = 0; i < numPages; ++i)
            {
                if ((static_cast<unsigned char>(vec[i]) & 1u) != 0u)
                {
                    ++residentPages;
                }
            }
        }
    }
    return std::min(residentPages * pageSize, logicalSize);
}

size_t HostMem::safeShrinkSize(size_t minSize)
{
    joinFill();
    if (mUsable.load(std::memory_order_acquire) == kFillFailed)
    {
        std::rethrow_exception(mFillFailure);
    }
    size_t const gran = mBacking.commitGranularity();
    size_t const regUnit = mBacking.registerUnit();
    size_t candidate = std::min(mSize, roundUp(minSize, gran));
    while (candidate < mSize)
    {
        size_t const targetRegEnd = candidate / regUnit * regUnit;
        size_t const boundary = mBacking.nextRegistrationBoundary(targetRegEnd);
        if (boundary <= targetRegEnd)
        {
            return candidate;
        }
        size_t const nextCandidate = std::min(mSize, roundUp(boundary, gran));
        if (nextCandidate <= candidate)
        {
            return mSize;
        }
        candidate = nextCandidate;
    }
    return mSize;
}

void HostMem::shrinkLive(size_t newSize)
{
    TLLM_CHECK_WITH_INFO(mVmSize != 0, "HostMem::shrinkLive called on a destroyed or empty allocation");
    joinFill();
    if (mUsable.load(std::memory_order_acquire) == kFillFailed)
    {
        std::rethrow_exception(mFillFailure);
    }
    if (newSize >= mSize)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(newSize % mBacking.commitGranularity() == 0,
        "HostMem size %zu is not a multiple of the commit granularity %zu", newSize, mBacking.commitGranularity());
    mSize = newSize;
    mUsable.store(newSize, std::memory_order_release);
    mBacking.shrinkToDirectly(newSize);
}

void HostMem::tryGrowSync(size_t newSize)
{
    TLLM_CHECK_WITH_INFO(mVmSize != 0, "HostMem::tryGrowSync called on a destroyed or empty allocation");
    joinFill();
    if (mUsable.load(std::memory_order_acquire) == kFillFailed)
    {
        std::rethrow_exception(mFillFailure);
    }
    if (newSize <= mSize)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(newSize % mBacking.commitGranularity() == 0,
        "HostMem size %zu is not a multiple of the commit granularity %zu", newSize, mBacking.commitGranularity());
    if (newSize > mVmSize)
    {
        throw OutOfPagesError("HostMem::tryGrowSync: resize to " + std::to_string(newSize)
            + " exceeds the reserved maximum of " + std::to_string(mVmSize) + "; raise the tier's maxQuota");
    }

    size_t const oldSize = mSize;
    try
    {
        mBacking.setTargetSize(newSize);
        while (mBacking.committedSize() != mBacking.targetSize())
        {
            mBacking.resizeStep(/*populated=*/false);
        }
        TLLM_CHECK_WITH_INFO(mBacking.targetSize() - mBacking.registeredSize() < mBacking.registerUnit(),
            "HostMem: %zu of %zu bytes unregistered at the target, which is a whole register unit of %zu or more",
            mBacking.targetSize() - mBacking.registeredSize(), mBacking.targetSize(), mBacking.registerUnit());
    }
    catch (...)
    {
        // Roll back only the speculative tail so the existing prefix stays committed, registered,
        // and usable without setting kFillFailed.
        mBacking.abortGrowTo(oldSize);
        throw;
    }
    mSize = newSize;
    mUsable.store(newSize, std::memory_order_release);
    mUsable.notify_all();
}

void HostMem::resize(size_t newSize)
{
    TLLM_CHECK_WITH_INFO(mVmSize != 0, "HostMem::resize called on a destroyed or empty allocation");

    // The fill must be finished before the mapping changes underneath it, and a
    // failed fill has to surface here rather than be resized over.
    joinFill();
    if (mUsable.load(std::memory_order_acquire) == kFillFailed)
    {
        std::rethrow_exception(mFillFailure);
    }

    if (newSize == mSize)
    {
        return;
    }

    TLLM_CHECK_WITH_INFO(newSize % mBacking.commitGranularity() == 0,
        "HostMem size %zu is not a multiple of the commit granularity %zu", newSize, mBacking.commitGranularity());
    TLLM_CHECK_WITH_INFO(newSize <= mVmSize,
        "HostMem resize to %zu exceeds the reserved maximum of %zu; raise the tier's maxQuota", newSize, mVmSize);

    mBacking.setTargetSize(newSize);
    if (newSize < mSize)
    {
        // Shrink within the existing reservation: only the tail is released and
        // the base address is unchanged. Done on this thread, because the caller
        // has already had to stop every consumer for the range to be releasable
        // at all, so there is nothing for a worker to overlap with.
        mSize = newSize;
        // Lowered before anything is released, not after, so no waiter is ever
        // holding a watermark that covers memory already gone.
        mUsable.store(newSize, std::memory_order_release);
        // A shrink releases pages rather than taking them, so there is nothing
        // for a helper to populate ahead of.
        fillToTarget(0);
        return;
    }

    // Grow: the address space is already reserved, so this only commits the new
    // tail. Everything below keeps its contents and its address.
    mSize = newSize;
    try
    {
        // No helpers once serving has begun: populating in parallel slows every
        // other thread in the process.
        startFill(0);
    }
    catch (...)
    {
        // mSize already names the larger range, so without this every later
        // wait past the old size would block on a watermark that no worker is
        // left to advance.
        mFillFailure = std::current_exception();
        mUsable.store(kFillFailed, std::memory_order_release);
        mUsable.notify_all();
        throw;
    }
    if (mWaitForFill)
    {
        waitUsable(mSize);
    }
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
