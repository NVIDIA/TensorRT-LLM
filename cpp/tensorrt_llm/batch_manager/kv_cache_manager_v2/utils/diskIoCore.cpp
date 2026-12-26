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

#include "kv_cache_manager_v2/utils/diskIoCore.h"
#include "tensorrt_llm/common/logger.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <unistd.h>
#include <utility>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

constexpr auto kRequiredWriteMaxWait = std::chrono::milliseconds(10);
constexpr auto kBackgroundWriteMaxWait = std::chrono::milliseconds(100);

std::atomic<uint64_t> sInjectedWriteFailures{0};
std::atomic<bool> sFailStagingAllocation{false};

template <typename Func>
bool loopedReadWrite(Func&& func, ssize_t size) noexcept
{
    ssize_t count = 0;
    while (count < size)
    {
        ssize_t const bytes = func(count);
        if (bytes <= 0)
        {
            if (bytes < 0 && errno == EINTR)
            {
                continue;
            }
            int const err = bytes < 0 ? errno : EIO;
            TLLM_LOG_ERROR("Disk read/write failed: %s\n", std::strerror(err));
            errno = err;
            return false;
        }
        count += bytes;
    }
    assert(count == size);
    return true;
}

bool isFlushSlotRetired(DiskPageSlotState const* slot) noexcept
{
    return slot != nullptr
        && (slot->retiring.load(std::memory_order_acquire) || slot->erased.load(std::memory_order_acquire)
            || (slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire)));
}

} // namespace

size_t parseDiskIoMaxWriteThreads(char const* env, bool* valid) noexcept
{
    if (env == nullptr || env[0] == '\0')
    {
        if (valid != nullptr)
        {
            *valid = true;
        }
        return 0;
    }
    size_t const len = std::strlen(env);
    for (size_t i = 0; i < len; ++i)
    {
        if (env[i] < '0' || env[i] > '9')
        {
            if (valid != nullptr)
            {
                *valid = false;
            }
            return 0;
        }
    }
    size_t parsed = 0;
    auto const [ptr, ec] = std::from_chars(env, env + len, parsed);
    if (ec != std::errc{} || ptr != env + len)
    {
        if (valid != nullptr)
        {
            *valid = false;
        }
        return 0;
    }
    if (valid != nullptr)
    {
        *valid = true;
    }
    return parsed;
}

size_t parseDiskIoMaxWriteThreadsEnv() noexcept
{
    char const* const env = std::getenv(kDiskIoMaxWriteThreadsEnvVar);
    bool valid = true;
    size_t const parsed = parseDiskIoMaxWriteThreads(env, &valid);
    if (!valid)
    {
        TLLM_LOG_WARNING("[kvCacheManagerV2Utils] ignoring invalid %s='%s'; disk writers remain uncapped",
            kDiskIoMaxWriteThreadsEnvVar, env);
        return 0;
    }
    return parsed;
}

bool diskWriteAll(int fd, ssize_t pos, void const* data, ssize_t size) noexcept
{
    return loopedReadWrite([=](ssize_t finished)
        { return ::pwrite(fd, static_cast<std::byte const*>(data) + finished, size - finished, pos + finished); },
        size);
}

bool diskReadAll(int fd, ssize_t pos, void* data, ssize_t size) noexcept
{
    return loopedReadWrite([=](ssize_t finished)
        { return ::pread(fd, static_cast<std::byte*>(data) + finished, size - finished, pos + finished); },
        size);
}

void setInjectedDiskWriteFailures(uint64_t count) noexcept
{
    sInjectedWriteFailures.store(count, std::memory_order_relaxed);
}

bool takeInjectedDiskWriteFailure() noexcept
{
    uint64_t remaining = sInjectedWriteFailures.load(std::memory_order_relaxed);
    while (remaining > 0)
    {
        if (sInjectedWriteFailures.compare_exchange_weak(remaining, remaining - 1, std::memory_order_relaxed))
        {
            return true;
        }
    }
    return false;
}

uint64_t injectedDiskWriteFailuresRemaining() noexcept
{
    return sInjectedWriteFailures.load(std::memory_order_acquire);
}

void setFailDiskStagingAllocation(bool fail) noexcept
{
    sFailStagingAllocation.store(fail, std::memory_order_relaxed);
}

bool failDiskStagingAllocation() noexcept
{
    return sFailStagingAllocation.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// StagedDiskPage
// ---------------------------------------------------------------------------

StagedDiskPage::StagedDiskPage(DiskWriteBehindCore& owner, std::shared_ptr<DiskWriteBehindInstance> instance,
    std::unique_ptr<std::byte[]> buffer, size_t size) noexcept
    : mOwner(owner)
    , mInstance(std::move(instance))
    , mBuffer(std::move(buffer))
    , mSize(size)
{
}

StagedDiskPage::~StagedDiskPage()
{
    mOwner.returnBufferAndUnreserve(std::move(mBuffer), mSize, mInstance);
}

// ---------------------------------------------------------------------------
// DiskWriteBehindCore
// ---------------------------------------------------------------------------

void DiskWriteBehindCore::setStateChangeCallback(StateChangeCallback cb) noexcept
{
    std::lock_guard<std::mutex> lock(mHookMutex);
    mOnStateChanged = std::move(cb);
}

void DiskWriteBehindCore::setUrgentReaderCallback(UrgentReaderCallback cb) noexcept
{
    std::lock_guard<std::mutex> lock(mHookMutex);
    mOnUrgentReader = std::move(cb);
}

void DiskWriteBehindCore::setPhysicalWriteHookForTesting(PhysicalWriteHook hook) noexcept
{
    std::lock_guard<std::mutex> lock(mHookMutex);
    mPhysicalWriteHook = std::move(hook);
    mHasWriteHook.store(static_cast<bool>(mPhysicalWriteHook), std::memory_order_release);
}

void DiskWriteBehindCore::invokePhysicalWriteHook(int fd, ssize_t pos, uint64_t seq, bool isFlush) const noexcept
{
    if (!mHasWriteHook.load(std::memory_order_acquire))
    {
        return;
    }
    PhysicalWriteHook hook;
    {
        std::lock_guard<std::mutex> lock(mHookMutex);
        hook = mPhysicalWriteHook;
    }
    if (hook)
    {
        try
        {
            hook(fd, pos, seq, isFlush);
        }
        catch (...)
        {
        }
    }
}

void DiskWriteBehindCore::notifyStateChange() const noexcept
{
    StateChangeCallback cb;
    {
        std::lock_guard<std::mutex> lock(mHookMutex);
        cb = mOnStateChanged;
    }
    if (cb)
    {
        cb();
    }
}

void DiskWriteBehindCore::notifyUrgentReader(int fd, ssize_t pos) const noexcept
{
    UrgentReaderCallback cb;
    {
        std::lock_guard<std::mutex> lock(mHookMutex);
        cb = mOnUrgentReader;
    }
    if (cb)
    {
        cb(fd, pos);
    }
}

DiskFileHandle::~DiskFileHandle() noexcept
{
    if (ownsFd && fd >= 0)
    {
        ::close(fd);
        fd = -1;
    }
}

void DiskInFlightUntrackedList::link(DiskInFlightUntrackedNode& node) noexcept
{
    std::lock_guard<std::mutex> lock(mutex);
    if (node.linked)
    {
        return;
    }
    node.prev = tail;
    node.next = nullptr;
    if (tail != nullptr)
    {
        tail->next = &node;
    }
    else
    {
        head = &node;
    }
    tail = &node;
    node.linked = true;
}

bool DiskInFlightUntrackedList::unlink(DiskInFlightUntrackedNode& node) noexcept
{
    std::lock_guard<std::mutex> lock(mutex);
    if (!node.linked)
    {
        return false;
    }
    if (node.prev != nullptr)
    {
        node.prev->next = node.next;
    }
    else
    {
        head = node.next;
    }
    if (node.next != nullptr)
    {
        node.next->prev = node.prev;
    }
    else
    {
        tail = node.prev;
    }
    node.prev = nullptr;
    node.next = nullptr;
    node.linked = false;
    return true;
}

bool DiskInFlightUntrackedList::hasPendingAfter(int targetFd, ssize_t pos, uint64_t minOrder) const noexcept
{
    std::lock_guard<std::mutex> lock(mutex);
    for (auto const* cur = head; cur != nullptr; cur = cur->next)
    {
        if (cur->enqueueOrder > minOrder && cur->matchPos != nullptr && cur->matchPos(cur->owner, targetFd, pos))
        {
            return true;
        }
    }
    return false;
}

void DiskInFlightUntrackedNodeSet::registerForFiles(DiskWriteBehindCore& wb, void const* owner, uint64_t enqueueOrder,
    DiskInFlightUntrackedNode::MatchPosFn matchFn,
    std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> const& distinctUntrackedFiles)
{
    if (distinctUntrackedFiles.empty())
    {
        return;
    }
    auto setupNode = [&](DiskInFlightUntrackedNode& node, std::shared_ptr<DiskFileHandle> const& handle) noexcept
    {
        node.fileHandle = handle;
        node.enqueueOrder = enqueueOrder;
        node.matchPos = matchFn;
        node.owner = owner;
        wb.registerInFlightUntrackedWrite(node);
    };
    if (distinctUntrackedFiles.size() > 1)
    {
        size_t const allocCount = distinctUntrackedFiles.size() - 1;
        extra = std::make_unique<DiskInFlightUntrackedNode[]>(allocCount);
        extraCount = allocCount;
    }
    setupNode(primary, distinctUntrackedFiles[0].second);
    for (size_t i = 0; i < extraCount; ++i)
    {
        setupNode(extra[i], distinctUntrackedFiles[i + 1].second);
    }
}

void DiskInFlightUntrackedNodeSet::unlinkAll(bool notifyWaiters) noexcept
{
    if (primary.core != nullptr)
    {
        primary.core->unregisterInFlightUntrackedWrite(primary, notifyWaiters);
    }
    for (size_t i = 0; i < extraCount; ++i)
    {
        if (extra[i].core != nullptr)
        {
            extra[i].core->unregisterInFlightUntrackedWrite(extra[i], notifyWaiters);
        }
    }
}

struct DiskWriteBehindCore::DeferredBufferRelease
{
    DiskWriteBehindCore& core;
    std::vector<std::unique_ptr<std::byte[]>> buffers;
    size_t bytes = 0;

    explicit DeferredBufferRelease(DiskWriteBehindCore& c) noexcept
        : core(c)
    {
    }

    // Must be called with core.mBufferMutex held. Accounts bytes in core.mReleasingBytes
    // until delete[] actually finishes outside the lock so live heap stays <= mBufferCapacity.
    void deferLocked(std::unique_ptr<std::byte[]>& buf, size_t bufSize) noexcept
    {
        if (buf == nullptr || bufSize == 0)
        {
            buf.reset();
            return;
        }
        try
        {
            buffers.push_back(std::move(buf));
            bytes += bufSize;
            core.mReleasingBytes += bufSize;
            ++core.mReleaseBeginEpoch;
        }
        catch (...)
        {
            // Extreme OOM: release synchronously inside lock so bytes are immediately freed.
            ++core.mReleaseBeginEpoch;
            buf.reset();
            core.mBufferCv.notify_all();
        }
    }

    // Must be called with core.mBufferMutex unlocked.
    void flushUnlocked() noexcept
    {
        if (buffers.empty() && bytes == 0)
        {
            return;
        }
        buffers.clear();
        size_t const released = bytes;
        bytes = 0;
        if (released > 0)
        {
            std::lock_guard<std::mutex> lock(core.mBufferMutex);
            assert(core.mReleasingBytes >= released);
            core.mReleasingBytes -= std::min(core.mReleasingBytes, released);
            core.mBufferCv.notify_all();
        }
    }

    ~DeferredBufferRelease() noexcept
    {
        flushUnlocked();
    }
};

void DiskWriteBehindCore::syncBufferCapacity(uint64_t configEpoch, size_t newCapacity, bool keepIdle) noexcept
{
    DeferredBufferRelease deferred(*this);
    {
        std::lock_guard<std::mutex> lock(mBufferMutex);
        if (configEpoch <= mBufferConfigEpoch)
        {
            return;
        }
        mBufferConfigEpoch = configEpoch;
        mBufferCapacity = newCapacity;
        mKeepIdleBuffers = keepIdle;
        auto trimOne = [this, &deferred]() -> bool
        {
            if (mFreeBuffers.empty())
            {
                return false;
            }
            auto it = std::prev(mFreeBuffers.end());
            size_t const bufSize = it->first;
            auto& bucket = it->second;
            assert(!bucket.empty());
            auto buf = std::move(bucket.back());
            bucket.pop_back();
            mFreeBytes -= bufSize;
            if (bucket.empty())
            {
                mFreeBuffers.erase(it);
            }
            deferred.deferLocked(buf, bufSize);
            return true;
        };
        if (!mKeepIdleBuffers)
        {
            while (trimOne())
            {
            }
        }
        else
        {
            while (mLiveAllocatedBytes + mAllocatingBytes + mFreeBytes > mBufferCapacity && trimOne())
            {
            }
        }
    }
}

std::shared_ptr<DiskWriteBehindInstance> DiskWriteBehindCore::registerInstance(size_t requestedBytes)
{
    auto instance = std::make_shared<DiskWriteBehindInstance>();
    size_t capSnapshot = 0;
    bool keepIdle = false;
    bool shouldSync = false;
    uint64_t epoch = 0;
    bool warnConflict = false;
    {
        std::lock_guard<std::mutex> lock(mQuotaMutex);
        instance->id = mNextInstanceId++;
        instance->requestedBytes = requestedBytes;
        instance->active.store(true, std::memory_order_release);
        if (requestedBytes > 0)
        {
            instance->isPositive = true;
            if (mProcessConfiguredCap == 0)
            {
                mProcessConfiguredCap = requestedBytes;
                if (!mTestOverrideActive)
                {
                    mCapacity = requestedBytes;
                    mCapacityAtomic.store(mCapacity, std::memory_order_release);
                }
            }
            else if (requestedBytes != mProcessConfiguredCap)
            {
                warnConflict = true;
            }
            size_t const activeCap = mTestOverrideActive ? mCapacity : mProcessConfiguredCap;
            instance->effectiveLimit.store(std::min(requestedBytes, activeCap), std::memory_order_release);
            ++mActivePositiveInstances;
            epoch = ++mConfigEpoch;
            capSnapshot = mCapacity;
            keepIdle = (mActivePositiveInstances > 0) || (mTestOverrideActive && mCapacity > 0);
            shouldSync = true;
        }
        else
        {
            instance->isPositive = false;
            instance->effectiveLimit.store(0, std::memory_order_release);
        }
    }
    if (warnConflict)
    {
        TLLM_LOG_WARNING(
            "[kvCacheManagerV2Utils] disk write-behind already uses process cap %zu B; requested %zu B uses effective "
            "limit %zu B for this instance",
            capSnapshot, requestedBytes, instance->effectiveLimit.load(std::memory_order_acquire));
    }
    if (shouldSync)
    {
        syncBufferCapacity(epoch, capSnapshot, keepIdle);
    }
    return instance;
}

void DiskWriteBehindCore::unregisterInstance(std::shared_ptr<DiskWriteBehindInstance> instance) noexcept
{
    if (instance == nullptr)
    {
        return;
    }
    size_t capSnapshot = 0;
    bool keepIdle = false;
    bool shouldTrim = false;
    uint64_t epoch = 0;
    {
        std::lock_guard<std::mutex> lock(mQuotaMutex);
        if (!instance->active.load(std::memory_order_acquire))
        {
            return;
        }
        instance->active.store(false, std::memory_order_release);
        instance->effectiveLimit.store(0, std::memory_order_release);
        if (instance->isPositive && mActivePositiveInstances > 0)
        {
            --mActivePositiveInstances;
            if (mActivePositiveInstances == 0)
            {
                epoch = ++mConfigEpoch;
                shouldTrim = true;
            }
        }
        capSnapshot = mCapacity;
        keepIdle = (mActivePositiveInstances > 0) || (mTestOverrideActive && mCapacity > 0);
    }
    if (shouldTrim)
    {
        syncBufferCapacity(epoch, capSnapshot, keepIdle);
    }
}

uint64_t DiskWriteBehindCore::registerFile(int fd, std::shared_ptr<DiskWriteBehindInstance> const& instance)
{
    std::lock_guard<std::mutex> lock(mQuotaMutex);
    uint64_t const gen = mNextFileGeneration++;
    mFdRegistry[fd] = std::make_shared<DiskFileHandle>(fd, gen, instance, /*ownsFd=*/false);
    return gen;
}

std::shared_ptr<DiskFileHandle> DiskWriteBehindCore::registerOwnedFile(
    int fd, std::shared_ptr<DiskWriteBehindInstance> const& instance)
{
    std::lock_guard<std::mutex> lock(mQuotaMutex);
    uint64_t const gen = mNextFileGeneration++;
    // Transfer ::close(fd) ownership only after map insertion succeeds so a std::bad_alloc from
    // mFdRegistry never double-closes fd alongside the caller's constructor rollback.
    auto handle = std::make_shared<DiskFileHandle>(fd, gen, instance, /*ownsFd=*/false);
    mFdRegistry[fd] = handle;
    handle->ownsFd = true;
    return handle;
}

DiskEmergencyBitmapReservation DiskWriteBehindCore::prepareFileSlots(
    std::shared_ptr<DiskFileHandle> const& handle, size_t slotSize, size_t slotCount) const
{
    DiskEmergencyBitmapReservation reservation;
    reservation.slotSize = slotSize;
    reservation.slotCount = slotCount;
    if (handle == nullptr || slotSize == 0)
    {
        return reservation;
    }
    size_t const wordsNeeded = (slotCount + 63) / 64;
    size_t currentWords = 0;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (handle->emergencySlotSize != 0 && handle->emergencySlotSize != slotSize)
        {
            return reservation;
        }
        currentWords = handle->emergencySlotBits.size();
    }
    if (wordsNeeded > currentWords)
    {
        // Allocate off-handle outside mPageMutex so a std::bad_alloc or later resizeFile() failure
        // leaves existing handle metadata and failure bits untouched.
        reservation.bits.assign(wordsNeeded, 0);
    }
    return reservation;
}

void DiskWriteBehindCore::commitFileSlots(
    std::shared_ptr<DiskFileHandle> const& handle, DiskEmergencyBitmapReservation& reservation) noexcept
{
    if (handle == nullptr || reservation.slotSize == 0)
    {
        return;
    }
    size_t const slotSize = reservation.slotSize;
    size_t const slotCount = reservation.slotCount;
    size_t const wordsNeeded = (slotCount + 63) / 64;
    std::lock_guard<std::mutex> lock(mPageMutex);
    if (handle->emergencySlotSize != 0 && handle->emergencySlotSize != slotSize)
    {
        // Slot size is invariant for a DiskSlotPool; never discard recorded bits on mismatched size.
        return;
    }
    if (wordsNeeded <= handle->emergencySlotBits.size())
    {
        if (slotCount < handle->emergencySlotCount && handle->emergencySlotFailedCount > 0)
        {
            for (size_t idx = slotCount; idx < handle->emergencySlotCount; ++idx)
            {
                uint64_t& word = handle->emergencySlotBits[idx >> 6];
                uint64_t const mask = uint64_t{1} << (idx & 63);
                if ((word & mask) != 0)
                {
                    word &= ~mask;
                    assert(handle->emergencySlotFailedCount > 0);
                    --handle->emergencySlotFailedCount;
                    if (handle->emergencyCountedInCore)
                    {
                        assert(mManagedFileEmergencyCount > 0);
                        --mManagedFileEmergencyCount;
                    }
                }
            }
            size_t detailWrite = 0;
            for (size_t i = 0; i < handle->emergencySlotDetailCount; ++i)
            {
                if (handle->emergencySlotDetails[i].slotIdx < slotCount)
                {
                    handle->emergencySlotDetails[detailWrite++] = handle->emergencySlotDetails[i];
                }
            }
            handle->emergencySlotDetailCount = detailWrite;
            if (handle->emergencySlotFailedCount == 0)
            {
                handle->emergencyDetailOverflow = false;
            }
            handle->hasEmergencyFailures.store(
                handle->emergencySlotFailedCount > 0 || handle->emergencyOverflow || handle->emergencyFallbackCount > 0,
                std::memory_order_release);
            updateHasEmergencyFailureLocked();
        }
        handle->emergencySlotSize = slotSize;
        handle->emergencySlotCount = slotCount;
        return;
    }
    if (reservation.bits.size() >= wordsNeeded && reservation.bits.size() >= handle->emergencySlotBits.size())
    {
        std::copy(handle->emergencySlotBits.begin(), handle->emergencySlotBits.end(), reservation.bits.begin());
        handle->emergencySlotBits.swap(reservation.bits);
        handle->emergencySlotSize = slotSize;
        handle->emergencySlotCount = std::max(handle->emergencySlotCount, slotCount);
    }
}

void DiskWriteBehindCore::reserveFileSlots(
    std::shared_ptr<DiskFileHandle> const& handle, size_t slotSize, size_t slotCount)
{
    if (handle == nullptr || slotSize == 0)
    {
        return;
    }
    for (;;)
    {
        auto reservation = prepareFileSlots(handle, slotSize, slotCount);
        size_t const wordsNeeded = (slotCount + 63) / 64;
        if (reservation.bits.empty())
        {
            std::lock_guard<std::mutex> lock(mPageMutex);
            if ((handle->emergencySlotSize != 0 && handle->emergencySlotSize != slotSize)
                || wordsNeeded <= handle->emergencySlotBits.size())
            {
                break;
            }
            continue;
        }
        commitFileSlots(handle, reservation);
        std::lock_guard<std::mutex> lock(mPageMutex);
        if ((handle->emergencySlotSize != 0 && handle->emergencySlotSize != slotSize)
            || handle->emergencySlotBits.size() >= wordsNeeded)
        {
            return;
        }
    }
    DiskEmergencyBitmapReservation shrinkOrNoop{{}, slotSize, slotCount};
    commitFileSlots(handle, shrinkOrNoop);
}

void DiskWriteBehindCore::retireFile(std::shared_ptr<DiskFileHandle> const& handle) noexcept
{
    if (handle == nullptr)
    {
        return;
    }
    // Atomically mark retired under handle->opMutex so tryAcquireOp() cannot start a new lease
    // after retireFile() returns, while never nesting opMutex with mPageMutex.
    handle->markRetired();
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        DiskPageKey const startKey{handle->fd, handle->fileGeneration, std::numeric_limits<ssize_t>::min()};
        for (auto it = mPages.lower_bound(startKey);
             it != mPages.end() && it->first.fd == handle->fd && it->first.fileGeneration == handle->fileGeneration;
             ++it)
        {
            it->second->retiring.store(true, std::memory_order_release);
            changed = true;
        }
        mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
        mPageCv.notify_all();
    }
    if (changed)
    {
        notifyStateChange();
    }
}

void DiskWriteBehindCore::unregisterFile(int fd, uint64_t fileGeneration) noexcept
{
    std::shared_ptr<DiskFileHandle> removed;
    {
        std::lock_guard<std::mutex> lock(mQuotaMutex);
        auto it = mFdRegistry.find(fd);
        if (it != mFdRegistry.end() && it->second != nullptr && it->second->fileGeneration == fileGeneration)
        {
            removed = std::move(it->second);
            mFdRegistry.erase(it);
        }
    }
    if (removed != nullptr)
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (removed->emergencyCountedInCore)
        {
            size_t const contribution = removed->emergencySlotFailedCount + (removed->emergencyOverflow ? 1 : 0);
            assert(mManagedFileEmergencyCount >= contribution);
            mManagedFileEmergencyCount -= contribution;
            removed->emergencyCountedInCore = false;
            updateHasEmergencyFailureLocked();
        }
    }
    removed.reset();
}

void DiskWriteBehindCore::resolveFile(
    int fd, uint64_t& fileGenerationOut, std::shared_ptr<DiskWriteBehindInstance>& instanceOut) const noexcept
{
    std::lock_guard<std::mutex> lock(mQuotaMutex);
    auto it = mFdRegistry.find(fd);
    if (it != mFdRegistry.end() && it->second != nullptr)
    {
        fileGenerationOut = it->second->fileGeneration;
        instanceOut = it->second->instance;
    }
    else
    {
        fileGenerationOut = 0;
        instanceOut.reset();
    }
}

std::shared_ptr<DiskFileHandle> DiskWriteBehindCore::resolveFileHandle(int fd) const noexcept
{
    std::lock_guard<std::mutex> lock(mQuotaMutex);
    auto it = mFdRegistry.find(fd);
    if (it != mFdRegistry.end())
    {
        return it->second;
    }
    return nullptr;
}

void DiskWriteBehindCore::registerInFlightUntrackedWrite(DiskInFlightUntrackedNode& node) noexcept
{
    node.core = this;
    auto& list = (node.fileHandle != nullptr) ? node.fileHandle->inFlightWrites : mUnregisteredInFlightWrites;
    list.link(node);
}

void DiskWriteBehindCore::unregisterInFlightUntrackedWrite(DiskInFlightUntrackedNode& node, bool notifyWaiters) noexcept
{
    auto& list = (node.fileHandle != nullptr) ? node.fileHandle->inFlightWrites : mUnregisteredInFlightWrites;
    bool const wasLinked = list.unlink(node);
    node.fileHandle.reset();
    node.core = nullptr;
    node.owner = nullptr;
    node.matchPos = nullptr;
    node.enqueueOrder = 0;
    if (wasLinked && notifyWaiters)
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
        mPageCv.notify_all();
    }
}

bool DiskWriteBehindCore::hasPendingUntrackedWriteAfter(
    int fd, std::shared_ptr<DiskFileHandle> const& handle, ssize_t pos, uint64_t minOrder) const noexcept
{
    auto const& list = (handle != nullptr) ? handle->inFlightWrites : mUnregisteredInFlightWrites;
    return list.hasPendingAfter(fd, pos, minOrder);
}

void DiskWriteBehindCore::setCapacityForTesting(size_t bytes) noexcept
{
    bool keepIdle = false;
    uint64_t epoch = 0;
    {
        std::lock_guard<std::mutex> lock(mQuotaMutex);
        mTestOverrideActive = (bytes > 0);
        mCapacity = bytes;
        mCapacityAtomic.store(mCapacity, std::memory_order_release);
        if (bytes == 0)
        {
            mProcessConfiguredCap = 0;
        }
        epoch = ++mConfigEpoch;
        keepIdle = (mActivePositiveInstances > 0) || (bytes > 0);
    }
    syncBufferCapacity(epoch, bytes, keepIdle);
}

bool DiskWriteBehindCore::tryReserveStaging(
    std::shared_ptr<DiskWriteBehindInstance> const& instance, size_t bytes) noexcept
{
    return tryReserveStagingPages(instance, bytes, /*maxPages=*/1) == 1;
}

size_t DiskWriteBehindCore::tryReserveStagingPages(
    std::shared_ptr<DiskWriteBehindInstance> const& instance, size_t pageBytes, size_t maxPages) noexcept
{
    if (pageBytes == 0 || maxPages == 0 || instance == nullptr)
    {
        return 0;
    }
    std::lock_guard<std::mutex> lock(mQuotaMutex);
    if (!instance->active.load(std::memory_order_acquire))
    {
        return 0;
    }
    size_t const effectiveLimit = std::min(instance->effectiveLimit.load(std::memory_order_acquire), mCapacity);
    if (effectiveLimit == 0 || instance->logicalReserved >= effectiveLimit || mLogicalReservedTotal >= mCapacity)
    {
        return 0;
    }
    size_t const avail = std::min(effectiveLimit - instance->logicalReserved, mCapacity - mLogicalReservedTotal);
    size_t const pages = std::min(maxPages, avail / pageBytes);
    if (pages == 0)
    {
        return 0;
    }
    size_t const bytes = pages * pageBytes;
    instance->logicalReserved += bytes;
    mLogicalReservedTotal += bytes;
    return pages;
}

void DiskWriteBehindCore::unreserveStaging(
    std::shared_ptr<DiskWriteBehindInstance> const& instance, size_t bytes) noexcept
{
    if (bytes == 0)
    {
        return;
    }
    std::lock_guard<std::mutex> lock(mQuotaMutex);
    assert(mLogicalReservedTotal >= bytes);
    mLogicalReservedTotal -= std::min(mLogicalReservedTotal, bytes);
    if (instance != nullptr)
    {
        assert(instance->logicalReserved >= bytes);
        instance->logicalReserved -= std::min(instance->logicalReserved, bytes);
    }
}

std::unique_ptr<std::byte[]> DiskWriteBehindCore::takeBuffer(size_t bytes)
{
    if (bytes == 0 || failDiskStagingAllocation())
    {
        throw std::bad_alloc();
    }
    DeferredBufferRelease deferred(*this);
    {
        std::unique_lock<std::mutex> lock(mBufferMutex);
        for (;;)
        {
            auto it = mFreeBuffers.find(bytes);
            if (it != mFreeBuffers.end() && !it->second.empty())
            {
                auto buf = std::move(it->second.back());
                it->second.pop_back();
                if (it->second.empty())
                {
                    mFreeBuffers.erase(it);
                }
                mFreeBytes -= bytes;
                mLiveAllocatedBytes += bytes;
                ++mBufferReuses;
                mPeakPhysicalBytes = std::max(mPeakPhysicalBytes, physicalBytesLocked());
                return buf;
            }
            if (bytes > mBufferCapacity || mLiveAllocatedBytes + mAllocatingBytes > mBufferCapacity - bytes)
            {
                throw std::bad_alloc();
            }
            if (physicalBytesLocked() <= mBufferCapacity - bytes)
            {
                mAllocatingBytes += bytes;
                mPeakPhysicalBytes = std::max(mPeakPhysicalBytes, physicalBytesLocked());
                break;
            }
            if (!mFreeBuffers.empty())
            {
                while (physicalBytesLocked() - deferred.bytes > mBufferCapacity - bytes && !mFreeBuffers.empty())
                {
                    auto evictIt = std::prev(mFreeBuffers.end());
                    size_t const evictSize = evictIt->first;
                    auto& bucket = evictIt->second;
                    assert(!bucket.empty());
                    auto buf = std::move(bucket.back());
                    bucket.pop_back();
                    mFreeBytes -= evictSize;
                    if (bucket.empty())
                    {
                        mFreeBuffers.erase(evictIt);
                    }
                    deferred.deferLocked(buf, evictSize);
                }
                if (deferred.bytes > 0)
                {
                    lock.unlock();
                    deferred.flushUnlocked();
                    lock.lock();
                }
                continue;
            }
            if (mReleasingBytes > 0)
            {
                mBufferCv.wait(lock);
                continue;
            }
            throw std::bad_alloc();
        }
    }

    std::unique_ptr<std::byte[]> fresh;
    try
    {
        fresh = std::make_unique<std::byte[]>(bytes);
    }
    catch (...)
    {
        std::lock_guard<std::mutex> lock(mBufferMutex);
        mAllocatingBytes -= bytes;
        mBufferCv.notify_all();
        throw;
    }

    {
        std::lock_guard<std::mutex> lock(mBufferMutex);
        mAllocatingBytes -= bytes;
        mLiveAllocatedBytes += bytes;
        ++mBufferAllocations;
        mPeakPhysicalBytes = std::max(mPeakPhysicalBytes, physicalBytesLocked());
    }
    return fresh;
}

void DiskWriteBehindCore::returnPhysicalBuffer(std::unique_ptr<std::byte[]> buffer, size_t bytes) noexcept
{
    std::unique_ptr<std::byte[]> toDestroy;
    size_t destroyBytes = 0;
    {
        std::lock_guard<std::mutex> lock(mBufferMutex);
        assert(mLiveAllocatedBytes >= bytes);
        mLiveAllocatedBytes -= std::min(mLiveAllocatedBytes, bytes);
        bool const fitsPhysical
            = mKeepIdleBuffers && bytes <= mBufferCapacity && (physicalBytesLocked() <= mBufferCapacity - bytes);
        if (buffer != nullptr && bytes > 0 && fitsPhysical)
        {
            try
            {
                auto [it, inserted] = mFreeBuffers.try_emplace(bytes);
                try
                {
                    it->second.push_back(std::move(buffer));
                    mFreeBytes += bytes;
                    if (mReleasingBytes > 0)
                    {
                        mBufferCv.notify_all();
                    }
                }
                catch (...)
                {
                    if (inserted && it->second.empty())
                    {
                        mFreeBuffers.erase(it);
                    }
                    throw;
                }
            }
            catch (...)
            {
                toDestroy = std::move(buffer);
                destroyBytes = bytes;
                mReleasingBytes += destroyBytes;
                ++mReleaseBeginEpoch;
            }
        }
        else if (buffer != nullptr)
        {
            toDestroy = std::move(buffer);
            destroyBytes = bytes;
            mReleasingBytes += destroyBytes;
            ++mReleaseBeginEpoch;
        }
    }
    if (toDestroy != nullptr)
    {
        toDestroy.reset();
        if (destroyBytes > 0)
        {
            std::lock_guard<std::mutex> lock(mBufferMutex);
            assert(mReleasingBytes >= destroyBytes);
            mReleasingBytes -= std::min(mReleasingBytes, destroyBytes);
            mBufferCv.notify_all();
        }
    }
}

void DiskWriteBehindCore::returnBufferAndUnreserve(std::unique_ptr<std::byte[]> buffer, size_t bytes,
    std::shared_ptr<DiskWriteBehindInstance> const& instance) noexcept
{
    returnPhysicalBuffer(std::move(buffer), bytes);
    // Release logical reservation AFTER returning the physical buffer to mFreeBuffers so the next waiter that claims
    // this logical quota immediately hits the free list with zero heap allocation churn.
    unreserveStaging(instance, bytes);
}

void DiskWriteBehindCore::trimIdleBuffers() noexcept
{
    DeferredBufferRelease deferred(*this);
    {
        std::lock_guard<std::mutex> lock(mBufferMutex);
        for (auto& [size, bucket] : mFreeBuffers)
        {
            for (auto& buf : bucket)
            {
                deferred.deferLocked(buf, size);
            }
        }
        mFreeBuffers.clear();
        mFreeBytes = 0;
    }
}

namespace
{

void setSlotStateCounters(DiskPageSlotState& slot, DiskPageState newState, std::atomic<size_t>& stagedCounter,
    std::atomic<size_t>& failedCounter) noexcept
{
    if (slot.state == newState)
    {
        return;
    }
    if (slot.state == DiskPageState::kStaged)
    {
        stagedCounter.fetch_sub(1, std::memory_order_relaxed);
    }
    else if (slot.state == DiskPageState::kFailed)
    {
        failedCounter.fetch_sub(1, std::memory_order_acq_rel);
        if (slot.fileHandle != nullptr)
        {
            slot.fileHandle->trackedFailedSlots.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    slot.state = newState;
    if (newState == DiskPageState::kStaged)
    {
        stagedCounter.fetch_add(1, std::memory_order_relaxed);
    }
    else if (newState == DiskPageState::kFailed)
    {
        failedCounter.fetch_add(1, std::memory_order_acq_rel);
        if (slot.fileHandle != nullptr)
        {
            slot.fileHandle->trackedFailedSlots.fetch_add(1, std::memory_order_acq_rel);
        }
    }
}

void mergeFailedExtent(ssize_t& currentExtent, ssize_t failedWriteBytes) noexcept
{
    if (failedWriteBytes < 0 || currentExtent < 0)
    {
        currentExtent = -1;
    }
    else if (failedWriteBytes > currentExtent)
    {
        currentExtent = failedWriteBytes;
    }
}

[[nodiscard]] bool extentCoversFailure(ssize_t failedExtent, ssize_t writeBytes) noexcept
{
    if (failedExtent < 0)
    {
        return false;
    }
    if (failedExtent == 0)
    {
        return true;
    }
    return writeBytes >= failedExtent;
}

void logRejectedDiskRead(
    char const* op, int fd, uint64_t fileGen, ssize_t pos, char const* reason, uint64_t rejectedCount) noexcept
{
    try
    {
        TLLM_LOG_ERROR(
            "[kvCacheManagerV2Utils] %s rejecting disk read fd=%d fileGen=%llu pos=%lld reason=%s "
            "rejectedFailedReads=%llu\n",
            op, fd, static_cast<unsigned long long>(fileGen), static_cast<long long>(pos), reason,
            static_cast<unsigned long long>(rejectedCount));
    }
    catch (...)
    {
    }
}

bool tryMapEmergencySlot(DiskFileHandle const* handle, ssize_t pos, size_t& slotIdxOut) noexcept
{
    if (handle == nullptr || handle->emergencySlotSize == 0 || pos < 0)
    {
        return false;
    }
    size_t const upos = static_cast<size_t>(pos);
    if (upos % handle->emergencySlotSize != 0)
    {
        return false;
    }
    size_t const idx = upos / handle->emergencySlotSize;
    if (idx >= handle->emergencySlotCount)
    {
        return false;
    }
    slotIdxOut = idx;
    return true;
}

DiskFileHandle::EmergencySlotDetail* findEmergencySlotDetailLocked(
    DiskFileHandle& handle, size_t slotIdx, size_t* indexOut = nullptr) noexcept
{
    for (size_t i = 0; i < handle.emergencySlotDetailCount; ++i)
    {
        if (handle.emergencySlotDetails[i].slotIdx == slotIdx)
        {
            if (indexOut != nullptr)
            {
                *indexOut = i;
            }
            return &handle.emergencySlotDetails[i];
        }
    }
    return nullptr;
}

DiskFileHandle::EmergencySlotDetail const* findEmergencySlotDetailLocked(
    DiskFileHandle const& handle, size_t slotIdx) noexcept
{
    for (size_t i = 0; i < handle.emergencySlotDetailCount; ++i)
    {
        if (handle.emergencySlotDetails[i].slotIdx == slotIdx)
        {
            return &handle.emergencySlotDetails[i];
        }
    }
    return nullptr;
}

} // namespace

void DiskWriteBehindCore::updateHasEmergencyFailureLocked() noexcept
{
    bool const any = mEmergencyFailedCount > 0 || mManagedFileEmergencyCount > 0 || mUnregisteredOverflowCount > 0
        || mUnregisteredGlobalOverflow;
    mHasEmergencyFailure.store(any, std::memory_order_release);
}

bool DiskWriteBehindCore::isEmergencyFailedLocked(DiskPageKey const& key, DiskFileHandle const* handle) const noexcept
{
    if (handle != nullptr)
    {
        if (handle->emergencyOverflow)
        {
            return true;
        }
        size_t slotIdx = 0;
        if (tryMapEmergencySlot(handle, key.pos, slotIdx)
            && (handle->emergencySlotBits[slotIdx >> 6] & (uint64_t{1} << (slotIdx & 63))) != 0)
        {
            return true;
        }
    }
    for (size_t i = 0; i < mEmergencyFailedCount; ++i)
    {
        if (mEmergencyFailed[i].key == key)
        {
            return true;
        }
    }
    if (handle == nullptr)
    {
        if (mUnregisteredGlobalOverflow)
        {
            return true;
        }
        for (size_t i = 0; i < mUnregisteredOverflowCount; ++i)
        {
            if (mUnregisteredOverflowFiles[i].fd == key.fd
                && mUnregisteredOverflowFiles[i].fileGeneration == key.fileGeneration)
            {
                return true;
            }
        }
    }
    return false;
}

bool DiskWriteBehindCore::hasActiveEmergencyWritersLocked(
    DiskPageKey const& key, DiskFileHandle const* handle) const noexcept
{
    if (!mHasEmergencyFailure.load(std::memory_order_relaxed))
    {
        return false;
    }
    if (handle != nullptr)
    {
        if (handle->emergencyOverflow && handle->activeUnalignedOverflowWriters > 0)
        {
            return true;
        }
        size_t slotIdx = 0;
        if (tryMapEmergencySlot(handle, key.pos, slotIdx)
            && (handle->emergencySlotBits[slotIdx >> 6] & (uint64_t{1} << (slotIdx & 63))) != 0)
        {
            if (auto const* detail = findEmergencySlotDetailLocked(*handle, slotIdx); detail != nullptr)
            {
                if (detail->activeWriters > 0)
                {
                    return true;
                }
            }
            else if (handle->activeOverflowEmergencyWriters > 0)
            {
                return true;
            }
        }
    }
    for (size_t i = 0; i < mEmergencyFailedCount; ++i)
    {
        if (mEmergencyFailed[i].key == key && mEmergencyFailed[i].activeFailedUntrackedWriters > 0)
        {
            return true;
        }
    }
    if (handle == nullptr && mActiveUnregisteredOverflowWriters > 0)
    {
        if (mUnregisteredGlobalOverflow)
        {
            return true;
        }
        for (size_t i = 0; i < mUnregisteredOverflowCount; ++i)
        {
            if (mUnregisteredOverflowFiles[i].fd == key.fd
                && mUnregisteredOverflowFiles[i].fileGeneration == key.fileGeneration)
            {
                return true;
            }
        }
    }
    return false;
}

bool DiskWriteBehindCore::isUnrepairableEmergencySlotLocked(
    DiskPageKey const& key, DiskFileHandle const* handle) const noexcept
{
    if (!mHasEmergencyFailure.load(std::memory_order_relaxed))
    {
        return false;
    }
    if (handle != nullptr)
    {
        if (handle->emergencyOverflow)
        {
            return true;
        }
        size_t slotIdx = 0;
        if (tryMapEmergencySlot(handle, key.pos, slotIdx)
            && (handle->emergencySlotBits[slotIdx >> 6] & (uint64_t{1} << (slotIdx & 63))) != 0)
        {
            if (auto const* detail = findEmergencySlotDetailLocked(*handle, slotIdx); detail != nullptr)
            {
                return detail->failedExtentBytes < 0;
            }
            // Bit is set without exact per-slot detail tracking (65th+ simultaneous OOM failure on this file).
            return true;
        }
    }
    if (handle == nullptr)
    {
        if (mUnregisteredGlobalOverflow)
        {
            return true;
        }
        for (size_t i = 0; i < mUnregisteredOverflowCount; ++i)
        {
            if (mUnregisteredOverflowFiles[i].fd == key.fd
                && mUnregisteredOverflowFiles[i].fileGeneration == key.fileGeneration)
            {
                return true;
            }
        }
    }
    for (size_t i = 0; i < mEmergencyFailedCount; ++i)
    {
        if (mEmergencyFailed[i].key == key && mEmergencyFailed[i].failedExtentBytes < 0)
        {
            return true;
        }
    }
    return false;
}

bool DiskWriteBehindCore::queryEmergencyPendingRecoveryLocked(DiskPageKey const& key, DiskFileHandle const* handle,
    uint64_t& failedSubmitOrderOut, ssize_t& failedExtentBytesOut) const noexcept
{
    failedSubmitOrderOut = 0;
    failedExtentBytesOut = 0;
    if (isUnrepairableEmergencySlotLocked(key, handle))
    {
        return false;
    }
    bool found = false;
    if (handle != nullptr)
    {
        size_t slotIdx = 0;
        if (tryMapEmergencySlot(handle, key.pos, slotIdx)
            && (handle->emergencySlotBits[slotIdx >> 6] & (uint64_t{1} << (slotIdx & 63))) != 0)
        {
            if (auto const* detail = findEmergencySlotDetailLocked(*handle, slotIdx); detail != nullptr)
            {
                failedSubmitOrderOut = std::max(failedSubmitOrderOut, detail->failedSubmitOrder);
                mergeFailedExtent(failedExtentBytesOut, detail->failedExtentBytes);
                found = true;
            }
        }
    }
    for (size_t i = 0; i < mEmergencyFailedCount; ++i)
    {
        if (mEmergencyFailed[i].key == key)
        {
            failedSubmitOrderOut = std::max(failedSubmitOrderOut, mEmergencyFailed[i].failedSubmitOrder);
            mergeFailedExtent(failedExtentBytesOut, mEmergencyFailed[i].failedExtentBytes);
            found = true;
            break;
        }
    }
    return found;
}

bool DiskWriteBehindCore::isStagedPageReadableLocked(
    DiskPageSlotState const& slot, DiskFileHandle const* handle, ssize_t readBytes) const noexcept
{
    if (slot.stagedPage == nullptr)
    {
        return false;
    }
    ssize_t const stagedBytes = static_cast<ssize_t>(slot.stagedPage->size());
    if (readBytes > 0 && stagedBytes < readBytes)
    {
        return false;
    }
    if (!extentCoversFailure(slot.failedExtentBytes, stagedBytes))
    {
        return false;
    }
    if (slot.failedSubmitOrder != 0 && slot.stagedSeq <= slot.failedSubmitOrder)
    {
        return false;
    }
    if (isEmergencyFailedLocked(slot.key, handle))
    {
        uint64_t emergencySubmitOrder = 0;
        ssize_t emergencyExtent = 0;
        if (!queryEmergencyPendingRecoveryLocked(slot.key, handle, emergencySubmitOrder, emergencyExtent))
        {
            return false;
        }
        if (hasActiveEmergencyWritersLocked(slot.key, handle) || slot.stagedSeq <= emergencySubmitOrder
            || !extentCoversFailure(emergencyExtent, stagedBytes))
        {
            return false;
        }
    }
    return true;
}

void DiskWriteBehindCore::recordEmergencyFailureLocked(DiskPageKey const& key, DiskFileHandle* handle,
    uint64_t submitOrder, uint64_t failOrder, ssize_t writeBytes, DiskUntrackedFailurePin* pinOut) noexcept
{
    bool const pinActive = (pinOut != nullptr && pinOut->slot == nullptr && !pinOut->emergency);
    size_t slotIdx = 0;
    if (tryMapEmergencySlot(handle, key.pos, slotIdx))
    {
        uint64_t& word = handle->emergencySlotBits[slotIdx >> 6];
        uint64_t const mask = uint64_t{1} << (slotIdx & 63);
        bool const newlyFailed = ((word & mask) == 0);
        if (newlyFailed)
        {
            word |= mask;
            ++handle->emergencySlotFailedCount;
            if (handle->emergencyCountedInCore)
            {
                ++mManagedFileEmergencyCount;
            }
            handle->hasEmergencyFailures.store(true, std::memory_order_release);
        }
        bool recordedDetail = false;
        if (auto* detail = findEmergencySlotDetailLocked(*handle, slotIdx); detail != nullptr)
        {
            detail->failedSubmitOrder = std::max(detail->failedSubmitOrder, submitOrder);
            detail->failedOrder = std::max(detail->failedOrder, failOrder);
            mergeFailedExtent(detail->failedExtentBytes, writeBytes);
            if (pinActive)
            {
                ++detail->activeWriters;
                pinOut->emergencyOnDetail = true;
                pinOut->emergencySlotIdx = slotIdx;
            }
            recordedDetail = true;
        }
        if (!recordedDetail && newlyFailed && handle->emergencySlotDetailCount < DiskFileHandle::kEmergencyDetailCap)
        {
            auto& d = handle->emergencySlotDetails[handle->emergencySlotDetailCount++];
            d.slotIdx = slotIdx;
            d.failedSubmitOrder = submitOrder;
            d.failedOrder = failOrder;
            d.activeWriters = pinActive ? size_t{1} : size_t{0};
            d.failedExtentBytes = writeBytes < 0 ? -1 : writeBytes;
            if (pinActive)
            {
                pinOut->emergencyOnDetail = true;
                pinOut->emergencySlotIdx = slotIdx;
            }
            recordedDetail = true;
        }
        if (!recordedDetail)
        {
            handle->emergencyDetailOverflow = true;
            if (pinActive)
            {
                ++handle->activeOverflowEmergencyWriters;
                pinOut->emergencyOnOverflow = true;
            }
        }
        updateHasEmergencyFailureLocked();
        return;
    }
    for (size_t i = 0; i < mEmergencyFailedCount; ++i)
    {
        if (mEmergencyFailed[i].key == key)
        {
            if (submitOrder > mEmergencyFailed[i].failedSubmitOrder)
            {
                mEmergencyFailed[i].failedSubmitOrder = submitOrder;
            }
            if (failOrder > mEmergencyFailed[i].failedOrder)
            {
                mEmergencyFailed[i].failedOrder = failOrder;
            }
            mergeFailedExtent(mEmergencyFailed[i].failedExtentBytes, writeBytes);
            if (pinActive)
            {
                ++mEmergencyFailed[i].activeFailedUntrackedWriters;
            }
            return;
        }
    }
    if (mEmergencyFailedCount < kEmergencyFailedCap)
    {
        mEmergencyFailed[mEmergencyFailedCount++] = EmergencyFailedEntry{
            key, submitOrder, failOrder, pinActive ? size_t{1} : size_t{0}, writeBytes < 0 ? -1 : writeBytes};
        if (handle != nullptr)
        {
            ++handle->emergencyFallbackCount;
            handle->hasEmergencyFailures.store(true, std::memory_order_release);
        }
    }
    else if (handle != nullptr)
    {
        if (!handle->emergencyOverflow)
        {
            handle->emergencyOverflow = true;
            if (handle->emergencyCountedInCore)
            {
                ++mManagedFileEmergencyCount;
            }
            handle->hasEmergencyFailures.store(true, std::memory_order_release);
        }
        if (pinActive)
        {
            ++handle->activeUnalignedOverflowWriters;
            pinOut->emergencyUnalignedOverflow = true;
        }
    }
    else
    {
        bool found = false;
        for (size_t i = 0; i < mUnregisteredOverflowCount; ++i)
        {
            if (mUnregisteredOverflowFiles[i].fd == key.fd
                && mUnregisteredOverflowFiles[i].fileGeneration == key.fileGeneration)
            {
                found = true;
                break;
            }
        }
        if (!found)
        {
            if (mUnregisteredOverflowCount < kEmergencyFailedCap)
            {
                mUnregisteredOverflowFiles[mUnregisteredOverflowCount++]
                    = UnregisteredOverflowFile{key.fd, key.fileGeneration};
            }
            else
            {
                mUnregisteredGlobalOverflow = true;
            }
        }
        if (pinActive)
        {
            ++mActiveUnregisteredOverflowWriters;
            pinOut->emergencyUnregisteredOverflow = true;
        }
    }
    updateHasEmergencyFailureLocked();
}

bool DiskWriteBehindCore::tryClearEmergencyFailureKeyLocked(DiskPageKey const& key, DiskFileHandle* handle,
    uint64_t submitOrder, uint64_t startOrder, ssize_t writeBytes, bool isTrackedWrite) noexcept
{
    if (!mHasEmergencyFailure.load(std::memory_order_relaxed))
    {
        return false;
    }
    bool cleared = false;
    size_t slotIdx = 0;
    if (tryMapEmergencySlot(handle, key.pos, slotIdx) && !handle->emergencyOverflow)
    {
        uint64_t& word = handle->emergencySlotBits[slotIdx >> 6];
        uint64_t const mask = uint64_t{1} << (slotIdx & 63);
        if ((word & mask) != 0)
        {
            size_t detailIndex = 0;
            if (auto* d = findEmergencySlotDetailLocked(*handle, slotIdx, &detailIndex); d != nullptr)
            {
                if (submitOrder <= d->failedSubmitOrder)
                {
                    d->failedOrder = std::max(d->failedOrder, nextOrderSeq());
                }
                else if (d->activeWriters == 0 && startOrder != 0 && startOrder > d->failedOrder
                    && extentCoversFailure(d->failedExtentBytes, writeBytes))
                {
                    word &= ~mask;
                    assert(handle->emergencySlotFailedCount > 0);
                    --handle->emergencySlotFailedCount;
                    if (handle->emergencyCountedInCore)
                    {
                        assert(mManagedFileEmergencyCount > 0);
                        --mManagedFileEmergencyCount;
                    }
                    handle->emergencySlotDetails[detailIndex]
                        = handle->emergencySlotDetails[--handle->emergencySlotDetailCount];
                    if (handle->emergencySlotFailedCount == 0)
                    {
                        handle->emergencyDetailOverflow = false;
                    }
                    handle->hasEmergencyFailures.store(handle->emergencySlotFailedCount > 0 || handle->emergencyOverflow
                            || handle->emergencyFallbackCount > 0,
                        std::memory_order_release);
                    cleared = true;
                }
            }
        }
    }
    if (mEmergencyFailedCount > 0)
    {
        size_t writeIdx = 0;
        for (size_t i = 0; i < mEmergencyFailedCount; ++i)
        {
            auto& entry = mEmergencyFailed[i];
            if (entry.key == key)
            {
                if (submitOrder <= entry.failedSubmitOrder)
                {
                    entry.failedOrder = std::max(entry.failedOrder, nextOrderSeq());
                    mEmergencyFailed[writeIdx++] = entry;
                }
                else if (entry.activeFailedUntrackedWriters == 0 && startOrder != 0 && startOrder > entry.failedOrder
                    && extentCoversFailure(entry.failedExtentBytes, writeBytes))
                {
                    if (handle != nullptr && handle->emergencyFallbackCount > 0)
                    {
                        --handle->emergencyFallbackCount;
                        handle->hasEmergencyFailures.store(handle->emergencySlotFailedCount > 0
                                || handle->emergencyOverflow || handle->emergencyFallbackCount > 0,
                            std::memory_order_release);
                    }
                    cleared = true;
                }
                else
                {
                    mEmergencyFailed[writeIdx++] = entry;
                }
            }
            else
            {
                mEmergencyFailed[writeIdx++] = entry;
            }
        }
        mEmergencyFailedCount = writeIdx;
    }
    (void) isTrackedWrite;
    if (cleared)
    {
        updateHasEmergencyFailureLocked();
    }
    return cleared;
}

void DiskWriteBehindCore::clearEmergencyFailuresForFileLocked(
    int fd, uint64_t fileGeneration, ssize_t minPos, DiskFileHandle* handle) noexcept
{
    if (handle != nullptr)
    {
        if (handle->emergencySlotSize > 0 && handle->emergencySlotFailedCount > 0)
        {
            size_t const startSlot = minPos <= 0
                ? 0
                : (static_cast<size_t>(minPos) + handle->emergencySlotSize - 1) / handle->emergencySlotSize;
            for (size_t idx = startSlot; idx < handle->emergencySlotCount; ++idx)
            {
                uint64_t& word = handle->emergencySlotBits[idx >> 6];
                uint64_t const mask = uint64_t{1} << (idx & 63);
                if ((word & mask) != 0)
                {
                    word &= ~mask;
                    assert(handle->emergencySlotFailedCount > 0);
                    --handle->emergencySlotFailedCount;
                    if (handle->emergencyCountedInCore)
                    {
                        assert(mManagedFileEmergencyCount > 0);
                        --mManagedFileEmergencyCount;
                    }
                }
            }
            size_t detailWrite = 0;
            for (size_t i = 0; i < handle->emergencySlotDetailCount; ++i)
            {
                if (handle->emergencySlotDetails[i].slotIdx < startSlot)
                {
                    handle->emergencySlotDetails[detailWrite++] = handle->emergencySlotDetails[i];
                }
            }
            handle->emergencySlotDetailCount = detailWrite;
            if (handle->emergencySlotFailedCount == 0)
            {
                handle->emergencyDetailOverflow = false;
            }
        }
        if (minPos <= 0 && handle->emergencyOverflow)
        {
            handle->emergencyOverflow = false;
            if (handle->emergencyCountedInCore)
            {
                assert(mManagedFileEmergencyCount > 0);
                --mManagedFileEmergencyCount;
            }
        }
    }
    size_t writeIdx = 0;
    for (size_t i = 0; i < mEmergencyFailedCount; ++i)
    {
        auto const& entry = mEmergencyFailed[i];
        auto const& k = entry.key;
        bool const match
            = (k.fd == fd && (fileGeneration == 0 || k.fileGeneration == fileGeneration) && k.pos >= minPos);
        if (match)
        {
            if (handle != nullptr && handle->emergencyFallbackCount > 0)
            {
                --handle->emergencyFallbackCount;
            }
        }
        else
        {
            mEmergencyFailed[writeIdx++] = entry;
        }
    }
    mEmergencyFailedCount = writeIdx;
    if (handle != nullptr)
    {
        handle->hasEmergencyFailures.store(
            handle->emergencySlotFailedCount > 0 || handle->emergencyOverflow || handle->emergencyFallbackCount > 0,
            std::memory_order_release);
    }
    if (handle == nullptr && minPos <= 0 && mUnregisteredOverflowCount > 0)
    {
        size_t ovIdx = 0;
        for (size_t i = 0; i < mUnregisteredOverflowCount; ++i)
        {
            auto const& ov = mUnregisteredOverflowFiles[i];
            bool const match = (ov.fd == fd && (fileGeneration == 0 || ov.fileGeneration == fileGeneration));
            if (!match)
            {
                mUnregisteredOverflowFiles[ovIdx++] = ov;
            }
        }
        mUnregisteredOverflowCount = ovIdx;
    }
    updateHasEmergencyFailureLocked();
}

void DiskWriteBehindCore::maybeGcSlotLocked(
    std::map<DiskPageKey, std::shared_ptr<DiskPageSlotState>>::iterator it) noexcept
{
    auto const& slot = it->second;
    if (slot->state == DiskPageState::kOnDisk && slot->stagedPage == nullptr && slot->enqueuedWrites == 0
        && slot->activePhysicalThreads == 0 && slot->activeReaders == 0 && slot->activeFailedUntrackedWriters == 0
        && slot->pendingFlushQueueOps == 0 && !slot->retiring)
    {
        if (slot->ownerInstance != nullptr)
        {
            slot->ownerInstance->trackedSlots.fetch_sub(1, std::memory_order_acq_rel);
        }
        slot->erased.store(true, std::memory_order_release);
        mPages.erase(it);
        mTrackedPages.store(mPages.size(), std::memory_order_release);
    }
}

bool DiskWriteBehindCore::hasTrackedState() const noexcept
{
    return mTrackedPages.load(std::memory_order_acquire) > 0 || mHasEmergencyFailure.load(std::memory_order_acquire);
}

std::shared_ptr<DiskPageSlotState> DiskWriteBehindCore::prepareWriteSlot(int fd, ssize_t pos, bool requireSlot,
    uint64_t& fileGenOut, std::shared_ptr<DiskWriteBehindInstance>& instOut, uint64_t* writeSeqOut)
{
    auto handle = resolveFileHandle(fd);
    fileGenOut = handle != nullptr ? handle->fileGeneration : 0;
    instOut = handle != nullptr ? handle->instance : nullptr;
    return prepareWriteSlotResolved(fd, pos, requireSlot, fileGenOut, instOut, handle, writeSeqOut);
}

std::shared_ptr<DiskPageSlotState> DiskWriteBehindCore::prepareWriteSlotResolved(int fd, ssize_t pos, bool requireSlot,
    uint64_t fileGen, std::shared_ptr<DiskWriteBehindInstance> const& inst,
    std::shared_ptr<DiskFileHandle> const& preHandle, uint64_t* writeSeqOut)
{
    if (writeSeqOut != nullptr)
    {
        *writeSeqOut = 0;
    }
    if (fileGen != 0 && (preHandle == nullptr || preHandle->fileGeneration != fileGen))
    {
        return nullptr;
    }
    std::shared_ptr<DiskFileHandle> const& handle = preHandle;
    if (handle != nullptr && handle->retired.load(std::memory_order_acquire))
    {
        return nullptr;
    }
    if (!requireSlot && isCleanZeroQuotaInstance(inst))
    {
        return nullptr;
    }

    DiskPageKey const key{fd, fileGen, pos};
    std::unique_lock<std::mutex> lock(mPageMutex);
    auto it = mPages.find(key);
    while (it != mPages.end() && it->second->retiring)
    {
        mPageCv.wait(lock);
        it = mPages.find(key);
    }
    if (it != mPages.end())
    {
        if (it->second->fileHandle != nullptr && it->second->fileHandle->retired.load(std::memory_order_acquire))
        {
            return nullptr;
        }
        ++it->second->enqueuedWrites;
        if (writeSeqOut != nullptr)
        {
            *writeSeqOut = nextOrderSeq();
        }
        return it->second;
    }
    if (!requireSlot && !isEmergencyFailedLocked(key, handle.get()))
    {
        return nullptr;
    }
    lock.unlock();
    if (handle != nullptr && handle->retired.load(std::memory_order_acquire))
    {
        return nullptr;
    }
    auto newSlot = std::make_shared<DiskPageSlotState>();
    lock.lock();
    if (handle != nullptr && handle->retired.load(std::memory_order_acquire))
    {
        return nullptr;
    }
    it = mPages.find(key);
    while (it != mPages.end() && it->second->retiring)
    {
        mPageCv.wait(lock);
        if (handle != nullptr && handle->retired.load(std::memory_order_acquire))
        {
            return nullptr;
        }
        it = mPages.find(key);
    }
    if (it != mPages.end())
    {
        if (it->second->fileHandle != nullptr && it->second->fileHandle->retired.load(std::memory_order_acquire))
        {
            return nullptr;
        }
        ++it->second->enqueuedWrites;
        if (it->second->fileHandle == nullptr && handle != nullptr)
        {
            it->second->fileHandle = std::move(handle);
            if (it->second->state == DiskPageState::kFailed)
            {
                it->second->fileHandle->trackedFailedSlots.fetch_add(1, std::memory_order_acq_rel);
            }
        }
        if (writeSeqOut != nullptr)
        {
            *writeSeqOut = nextOrderSeq();
        }
        return it->second;
    }
    if (!requireSlot && !isEmergencyFailedLocked(key, handle.get()))
    {
        return nullptr;
    }
    newSlot->key = key;
    newSlot->ownerInstance = inst;
    newSlot->fileHandle = std::move(handle);
    newSlot->enqueuedWrites = 1;
    mPages.emplace(key, newSlot);
    if (inst != nullptr)
    {
        inst->trackedSlots.fetch_add(1, std::memory_order_release);
    }
    mTrackedPages.store(mPages.size(), std::memory_order_release);
    if (writeSeqOut != nullptr)
    {
        *writeSeqOut = nextOrderSeq();
    }
    return newSlot;
}

void DiskWriteBehindCore::cancelPreparedWrite(
    std::shared_ptr<DiskPageSlotState> const& slot, bool markFailed, uint64_t writeSeq, ssize_t writeBytes) noexcept
{
    if (slot == nullptr)
    {
        return;
    }
    std::shared_ptr<StagedDiskPage> released;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (slot->enqueuedWrites > 0)
        {
            --slot->enqueuedWrites;
        }
        bool const fileRetired
            = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
        if (markFailed && !slot->erased && !slot->retiring && !fileRetired)
        {
            uint64_t const effSeq = writeSeq != 0 ? writeSeq : nextOrderSeq();
            // Advance latestSeq only when this cancelled write is not already superseded by a newer write.
            // Advancing latestSeq also invalidates any older still-running write so it cannot publish stale data.
            if (effSeq >= slot->latestSeq)
            {
                slot->latestSeq = effSeq;
                released = std::move(slot->stagedPage);
                slot->stagedSeq = 0;
                slot->flushPermanentlyFailed = false;
                uint64_t const failOrder = nextOrderSeq();
                slot->failedOrder = std::max(slot->failedOrder, failOrder);
                slot->failedSubmitOrder = std::max(slot->failedSubmitOrder, effSeq);
                mergeFailedExtent(slot->failedExtentBytes, writeBytes);
                setSlotStateCounters(*slot, DiskPageState::kFailed, mStagedPages, mFailedPages);
                slot->retainedFailureReported = false;
            }
        }
        auto it = mPages.find(slot->key);
        if (it != mPages.end() && it->second.get() == slot.get())
        {
            maybeGcSlotLocked(it);
        }
        mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
        mPageCv.notify_all();
    }
    released.reset();
    notifyStateChange();
}

bool DiskWriteBehindCore::isKnownFailedForRead(int fd, ssize_t pos) const noexcept
{
    if (!hasTrackedState())
    {
        return false;
    }
    auto handle = resolveFileHandle(fd);
    uint64_t const fileGen = handle != nullptr ? handle->fileGeneration : 0;
    std::shared_ptr<DiskWriteBehindInstance> const inst = handle != nullptr ? handle->instance : nullptr;
    if (inst != nullptr && inst->effectiveLimit.load(std::memory_order_acquire) == 0
        && inst->trackedSlots.load(std::memory_order_acquire) == 0
        && !mHasEmergencyFailure.load(std::memory_order_acquire))
    {
        return false;
    }
    DiskPageKey const key{fd, fileGen, pos};
    for (;;)
    {
        uint64_t failedSubmitOrder = 0;
        uint64_t beforeEpoch = 0;
        std::shared_ptr<DiskFileHandle> handleForCheck = handle;
        {
            std::lock_guard<std::mutex> lock(mPageMutex);
            beforeEpoch = mStateEpoch.load(std::memory_order_acquire);
            if (isEmergencyFailedLocked(key, handle.get()))
            {
                return true;
            }
            auto it = mPages.find(key);
            if (it == mPages.end())
            {
                return false;
            }
            auto const& slot = it->second;
            if (slot->state != DiskPageState::kFailed || slot->enqueuedWrites > 0)
            {
                return false;
            }
            failedSubmitOrder = slot->failedSubmitOrder;
            if (slot->fileHandle != nullptr)
            {
                handleForCheck = slot->fileHandle;
            }
        }
        if (hasPendingUntrackedWriteAfter(fd, handleForCheck, pos, failedSubmitOrder))
        {
            return false;
        }
        if (mStateEpoch.load(std::memory_order_acquire) == beforeEpoch)
        {
            return true;
        }
    }
}

bool DiskWriteBehindCore::hasUnsettledWrite(int fd, ssize_t pos) const noexcept
{
    if (!hasTrackedState())
    {
        return false;
    }
    uint64_t fileGen = 0;
    std::shared_ptr<DiskWriteBehindInstance> inst;
    resolveFile(fd, fileGen, inst);
    if (inst != nullptr && inst->effectiveLimit.load(std::memory_order_acquire) == 0
        && inst->trackedSlots.load(std::memory_order_acquire) == 0)
    {
        return false;
    }
    DiskPageKey const key{fd, fileGen, pos};
    std::lock_guard<std::mutex> lock(mPageMutex);
    auto it = mPages.find(key);
    if (it == mPages.end())
    {
        return false;
    }
    auto const& slot = it->second;
    return slot->enqueuedWrites > 0 || slot->state == DiskPageState::kStaging
        || slot->state == DiskPageState::kDirectWriting
        || (slot->state == DiskPageState::kOnDisk && slot->activePhysicalThreads > 0);
}

bool DiskWriteBehindCore::preflightReadSource(int fd, ssize_t pos) noexcept
{
    if (!hasTrackedState())
    {
        return true;
    }
    auto handle = resolveFileHandle(fd);
    uint64_t const fileGen = handle != nullptr ? handle->fileGeneration : 0;
    std::shared_ptr<DiskWriteBehindInstance> const inst = handle != nullptr ? handle->instance : nullptr;
    return preflightReadSourceResolved(fd, pos, fileGen, inst, handle, /*readBytes=*/0);
}

bool DiskWriteBehindCore::preflightReadSourceResolved(int fd, ssize_t pos, uint64_t fileGen,
    std::shared_ptr<DiskWriteBehindInstance> const& inst, std::shared_ptr<DiskFileHandle> const& preHandle,
    ssize_t readBytes) noexcept
{
    if (fileGen != 0 && (preHandle == nullptr || preHandle->fileGeneration != fileGen))
    {
        return false;
    }
    std::shared_ptr<DiskFileHandle> const& fileHandle = preHandle;
    if (fileHandle != nullptr && fileHandle->retired.load(std::memory_order_acquire))
    {
        return false;
    }
    if (!hasTrackedState() || isCleanZeroQuotaInstance(inst))
    {
        return true;
    }
    DiskPageKey const key{fd, fileGen, pos};
    char const* rejectReason = nullptr;
    uint64_t rejectCount = 0;
    {
        std::unique_lock<std::mutex> lock(mPageMutex);
        for (;;)
        {
            if (fileHandle != nullptr && fileHandle->retired.load(std::memory_order_acquire))
            {
                rejectCount = ++mRejectedFailedReads;
                rejectReason = "file_retired";
                break;
            }
            auto it = mPages.find(key);
            if (isEmergencyFailedLocked(key, fileHandle.get()))
            {
                if (it != mPages.end())
                {
                    auto const& slot = it->second;
                    bool const slotFileRetired
                        = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
                    if (slot->retiring || slotFileRetired)
                    {
                        rejectCount = ++mRejectedFailedReads;
                        rejectReason = slotFileRetired ? "file_retired" : "slot_retiring";
                        break;
                    }
                    if (slot->enqueuedWrites == 0 && slot->state == DiskPageState::kStaged
                        && isStagedPageReadableLocked(*slot, fileHandle.get(), readBytes))
                    {
                        return true;
                    }
                    if (slot->enqueuedWrites > 0 || slot->state == DiskPageState::kStaging
                        || slot->state == DiskPageState::kDirectWriting)
                    {
                        auto waitSlot = slot;
                        waitSlot->urgentReaders.fetch_add(1, std::memory_order_acq_rel);
                        uint64_t const beforeEpoch = mStateEpoch.load(std::memory_order_acquire);
                        lock.unlock();
                        notifyUrgentReader(fd, pos);
                        lock.lock();
                        if (mStateEpoch.load(std::memory_order_acquire) == beforeEpoch)
                        {
                            mPageCv.wait(lock);
                        }
                        waitSlot->urgentReaders.fetch_sub(1, std::memory_order_acq_rel);
                        continue;
                    }
                }
                uint64_t emergencySubmitOrder = 0;
                ssize_t emergencyExtent = 0;
                if (queryEmergencyPendingRecoveryLocked(key, fileHandle.get(), emergencySubmitOrder, emergencyExtent))
                {
                    uint64_t const beforeEpoch = mStateEpoch.load(std::memory_order_acquire);
                    lock.unlock();
                    bool const pendingRecovery
                        = hasPendingUntrackedWriteAfter(fd, fileHandle, pos, emergencySubmitOrder);
                    if (pendingRecovery)
                    {
                        lock.lock();
                        if (mStateEpoch.load(std::memory_order_acquire) == beforeEpoch)
                        {
                            mPageCv.wait(lock);
                        }
                        continue;
                    }
                    lock.lock();
                    if (mStateEpoch.load(std::memory_order_acquire) != beforeEpoch)
                    {
                        continue;
                    }
                }
                rejectCount = ++mRejectedFailedReads;
                rejectReason = "emergency_failed";
                break;
            }
            if (it == mPages.end())
            {
                return true;
            }
            auto const& slot = it->second;
            bool const slotFileRetired
                = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
            if (slot->retiring || slotFileRetired)
            {
                rejectCount = ++mRejectedFailedReads;
                rejectReason = slotFileRetired ? "file_retired" : "slot_retiring";
                break;
            }
            if (slot->enqueuedWrites == 0)
            {
                if (slot->state == DiskPageState::kStaged)
                {
                    if (isStagedPageReadableLocked(*slot, fileHandle.get(), readBytes))
                    {
                        return true;
                    }
                    rejectCount = ++mRejectedFailedReads;
                    rejectReason = "staged_short_extent";
                    break;
                }
                if (slot->state == DiskPageState::kFailed)
                {
                    uint64_t const failedSubmitOrder = slot->failedSubmitOrder;
                    auto handleForCheck = slot->fileHandle != nullptr ? slot->fileHandle : fileHandle;
                    uint64_t const beforeEpoch = mStateEpoch.load(std::memory_order_acquire);
                    lock.unlock();
                    bool const pendingRecovery
                        = hasPendingUntrackedWriteAfter(fd, handleForCheck, pos, failedSubmitOrder);
                    if (pendingRecovery)
                    {
                        lock.lock();
                        if (mStateEpoch.load(std::memory_order_acquire) == beforeEpoch)
                        {
                            mPageCv.wait(lock);
                        }
                        continue;
                    }
                    lock.lock();
                    if (mStateEpoch.load(std::memory_order_acquire) != beforeEpoch)
                    {
                        continue;
                    }
                    rejectCount = ++mRejectedFailedReads;
                    rejectReason = "page_failed";
                    break;
                }
                if (slot->state == DiskPageState::kOnDisk && slot->activePhysicalThreads == 0
                    && slot->activeFailedUntrackedWriters == 0)
                {
                    return true;
                }
            }
            auto waitSlot = slot;
            waitSlot->urgentReaders.fetch_add(1, std::memory_order_acq_rel);
            uint64_t const beforeEpoch = mStateEpoch.load(std::memory_order_acquire);
            // Publish urgentReaders BEFORE promoting queued background writes outside mPageMutex so submit() and
            // promoteSlot() linearize under DiskIoPoolCore::mMutex without nested locks or lost promotions.
            lock.unlock();
            notifyUrgentReader(fd, pos);
            lock.lock();
            if (mStateEpoch.load(std::memory_order_acquire) == beforeEpoch)
            {
                auto it2 = mPages.find(key);
                if (it2 != mPages.end() && it2->second.get() == waitSlot.get() && !waitSlot->retiring
                    && (waitSlot->enqueuedWrites > 0 || waitSlot->state == DiskPageState::kStaging
                        || waitSlot->state == DiskPageState::kDirectWriting
                        || (waitSlot->state == DiskPageState::kOnDisk
                            && (waitSlot->activePhysicalThreads > 0 || waitSlot->activeFailedUntrackedWriters > 0))))
                {
                    mPageCv.wait(lock);
                }
            }
            waitSlot->urgentReaders.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    logRejectedDiskRead("preflightReadSource", fd, fileGen, pos, rejectReason, rejectCount);
    return false;
}

size_t DiskWriteBehindCore::processCapacityBytes() const noexcept
{
    return mCapacityAtomic.load(std::memory_order_acquire);
}

uint64_t DiskWriteBehindCore::activateStagedWrite(
    std::shared_ptr<DiskPageSlotState> const& slot, uint64_t writeSeq) noexcept
{
    assert(slot != nullptr);
    std::shared_ptr<StagedDiskPage> released;
    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (slot->enqueuedWrites > 0)
        {
            --slot->enqueuedWrites;
        }
        bool const fileRetired
            = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
        uint64_t const effSeq = writeSeq != 0 ? writeSeq : nextOrderSeq();
        if (!slot->erased && !slot->retiring && !fileRetired && effSeq >= slot->latestSeq)
        {
            slot->latestSeq = effSeq;
            seq = effSeq;
            released = std::move(slot->stagedPage);
            slot->stagedSeq = 0;
            slot->activeWriteStartOrder = 0;
            slot->flushPermanentlyFailed = false;
            setSlotStateCounters(*slot, DiskPageState::kStaging, mStagedPages, mFailedPages);
        }
        else
        {
            auto it = mPages.find(slot->key);
            if (it != mPages.end() && it->second.get() == slot.get())
            {
                maybeGcSlotLocked(it);
            }
        }
        mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
        mPageCv.notify_all();
    }
    released.reset();
    return seq;
}

bool DiskWriteBehindCore::publishStagedPage(std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq,
    std::shared_ptr<StagedDiskPage> page, bool reserveFlushQueueOp) noexcept
{
    assert(slot != nullptr);
    std::shared_ptr<StagedDiskPage> released;
    bool published = false;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        bool const fileRetired
            = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
        if (seq != 0 && !slot->erased && !slot->retiring && !fileRetired && seq == slot->latestSeq)
        {
            released = std::move(slot->stagedPage);
            slot->stagedPage = std::move(page);
            slot->stagedSeq = seq;
            slot->activeWriteStartOrder = 0;
            slot->flushPermanentlyFailed = false;
            slot->retainedFailureReported = false;
            if (reserveFlushQueueOp)
            {
                ++slot->pendingFlushQueueOps;
            }
            setSlotStateCounters(*slot, DiskPageState::kStaged, mStagedPages, mFailedPages);
            published = true;
            mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
            mPageCv.notify_all();
        }
        else
        {
            released = std::move(page);
        }
    }
    released.reset();
    if (published)
    {
        notifyStateChange();
    }
    return published;
}

void DiskWriteBehindCore::releasePendingFlushQueueOp(std::shared_ptr<DiskPageSlotState> const& slot) noexcept
{
    if (slot == nullptr)
    {
        return;
    }
    std::lock_guard<std::mutex> lock(mPageMutex);
    assert(slot->pendingFlushQueueOps > 0);
    --slot->pendingFlushQueueOps;
    auto it = mPages.find(slot->key);
    if (it != mPages.end() && it->second.get() == slot.get())
    {
        maybeGcSlotLocked(it);
    }
    mPageCv.notify_all();
}

bool DiskWriteBehindCore::fallbackStagedToDirect(
    std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq, size_t piecesPerTask, ssize_t writeBytes) noexcept
{
    assert(slot != nullptr);
    std::shared_ptr<StagedDiskPage> released;
    bool active = false;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        bool const fileRetired
            = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
        if (seq != 0 && !slot->erased && !slot->retiring && !fileRetired && seq == slot->latestSeq)
        {
            released = std::move(slot->stagedPage);
            slot->stagedSeq = 0;
            slot->flushPermanentlyFailed = false;
            setSlotStateCounters(*slot, DiskPageState::kDirectWriting, mStagedPages, mFailedPages);
            slot->directWriteRemainingPieces = piecesPerTask;
            slot->directWriteFailed = false;
            slot->activeWriteBytes = writeBytes;
            slot->activeWriteStartOrder = 0;
            active = true;
            mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
            mPageCv.notify_all();
        }
    }
    released.reset();
    return active;
}

uint64_t DiskWriteBehindCore::activateDirectWrite(std::shared_ptr<DiskPageSlotState> const& slot, size_t piecesPerTask,
    uint64_t writeSeq, ssize_t writeBytes) noexcept
{
    assert(slot != nullptr);
    std::shared_ptr<StagedDiskPage> released;
    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (slot->enqueuedWrites > 0)
        {
            --slot->enqueuedWrites;
        }
        bool const fileRetired
            = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
        uint64_t const effSeq = writeSeq != 0 ? writeSeq : nextOrderSeq();
        if (!slot->erased && !slot->retiring && !fileRetired && effSeq >= slot->latestSeq)
        {
            slot->latestSeq = effSeq;
            seq = effSeq;
            released = std::move(slot->stagedPage);
            slot->stagedSeq = 0;
            slot->flushPermanentlyFailed = false;
            setSlotStateCounters(*slot, DiskPageState::kDirectWriting, mStagedPages, mFailedPages);
            slot->directWriteRemainingPieces = piecesPerTask;
            slot->directWriteFailed = false;
            slot->activeWriteBytes = writeBytes;
            slot->activeWriteStartOrder = 0;
        }
        else
        {
            auto it = mPages.find(slot->key);
            if (it != mPages.end() && it->second.get() == slot.get())
            {
                maybeGcSlotLocked(it);
            }
        }
        mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
        mPageCv.notify_all();
    }
    released.reset();
    return seq;
}

DiskPageOpStatus DiskWriteBehindCore::tryBeginDirectWritePiece(
    std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq, uint64_t& observedEpochOut) noexcept
{
    assert(slot != nullptr);
    std::lock_guard<std::mutex> lock(mPageMutex);
    bool const fileRetired = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
    if (seq == 0 || slot->erased || slot->retiring || fileRetired || seq < slot->latestSeq)
    {
        return DiskPageOpStatus::kSuperseded;
    }
    if (slot->activeReaders > 0 || slot->activeFailedUntrackedWriters > 0
        || hasActiveEmergencyWritersLocked(slot->key, slot->fileHandle.get())
        || (slot->activePhysicalThreads > 0 && slot->activePhysicalSeq != seq))
    {
        observedEpochOut = mStateEpoch.load(std::memory_order_acquire);
        return DiskPageOpStatus::kWaitOlder;
    }
    if (slot->activeWriteStartOrder == 0)
    {
        slot->activeWriteStartOrder = nextOrderSeq();
    }
    slot->activePhysicalSeq = seq;
    ++slot->activePhysicalThreads;
    return DiskPageOpStatus::kStart;
}

void DiskWriteBehindCore::endDirectWritePiece(
    std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq, bool pieceOk, bool ranPhysical) noexcept
{
    assert(slot != nullptr);
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (ranPhysical)
        {
            assert(slot->activePhysicalThreads > 0);
            --slot->activePhysicalThreads;
            if (slot->activePhysicalThreads == 0)
            {
                slot->activePhysicalSeq = 0;
            }
        }
        bool const fileRetired
            = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
        if (seq != 0 && !slot->erased && !slot->retiring && !fileRetired && seq == slot->latestSeq
            && slot->state == DiskPageState::kDirectWriting)
        {
            if (!pieceOk)
            {
                slot->directWriteFailed = true;
            }
            if (slot->directWriteRemainingPieces > 0)
            {
                --slot->directWriteRemainingPieces;
            }
            if (slot->directWriteRemainingPieces == 0)
            {
                ssize_t const writeBytes = slot->activeWriteBytes;
                uint64_t const startOrder = slot->activeWriteStartOrder;
                if (slot->directWriteFailed)
                {
                    uint64_t const failOrder = nextOrderSeq();
                    slot->failedOrder = std::max(slot->failedOrder, failOrder);
                    slot->failedSubmitOrder = std::max(slot->failedSubmitOrder, seq);
                    mergeFailedExtent(slot->failedExtentBytes, writeBytes);
                    setSlotStateCounters(*slot, DiskPageState::kFailed, mStagedPages, mFailedPages);
                    slot->retainedFailureReported = false;
                }
                else
                {
                    bool const emergencyHadFailure = isEmergencyFailedLocked(slot->key, slot->fileHandle.get());
                    if (emergencyHadFailure)
                    {
                        static_cast<void>(tryClearEmergencyFailureKeyLocked(
                            slot->key, slot->fileHandle.get(), seq, startOrder, writeBytes, /*isTrackedWrite=*/true));
                    }
                    bool const emergencyStillFailed = isEmergencyFailedLocked(slot->key, slot->fileHandle.get());
                    bool const slotFailureBlocks
                        = (slot->failedSubmitOrder != 0
                              && (seq <= slot->failedSubmitOrder || startOrder == 0 || startOrder <= slot->failedOrder))
                        || !extentCoversFailure(slot->failedExtentBytes, writeBytes);
                    if (!emergencyStillFailed && !slotFailureBlocks)
                    {
                        slot->failedSubmitOrder = 0;
                        slot->failedOrder = 0;
                        slot->failedExtentBytes = 0;
                        setSlotStateCounters(*slot, DiskPageState::kOnDisk, mStagedPages, mFailedPages);
                        slot->retainedFailureReported = false;
                    }
                    else
                    {
                        if (slot->failedSubmitOrder != 0 && seq <= slot->failedSubmitOrder)
                        {
                            slot->failedOrder = std::max(slot->failedOrder, nextOrderSeq());
                        }
                        setSlotStateCounters(*slot, DiskPageState::kFailed, mStagedPages, mFailedPages);
                    }
                }
            }
        }
        auto it = mPages.find(slot->key);
        if (it != mPages.end() && it->second.get() == slot.get())
        {
            maybeGcSlotLocked(it);
        }
        mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
        mPageCv.notify_all();
    }
    notifyStateChange();
}

DiskPageOpStatus DiskWriteBehindCore::tryBeginFlush(std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq,
    StagedDiskPage const* page, uint64_t& observedEpochOut, bool reservePendingQueueOpOnWait) noexcept
{
    assert(slot != nullptr);
    std::lock_guard<std::mutex> lock(mPageMutex);
    bool const fileRetired = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
    if (seq == 0 || slot->erased || slot->retiring || fileRetired || slot->stagedPage.get() != page
        || slot->stagedSeq != seq || seq != slot->latestSeq)
    {
        return DiskPageOpStatus::kSuperseded;
    }
    if (slot->activeReaders > 0 || slot->activePhysicalThreads > 0 || slot->activeFailedUntrackedWriters > 0
        || hasActiveEmergencyWritersLocked(slot->key, slot->fileHandle.get()))
    {
        observedEpochOut = mStateEpoch.load(std::memory_order_acquire);
        if (reservePendingQueueOpOnWait)
        {
            ++slot->pendingFlushQueueOps;
        }
        return DiskPageOpStatus::kWaitOlder;
    }
    if (slot->activeWriteStartOrder == 0)
    {
        slot->activeWriteStartOrder = nextOrderSeq();
    }
    slot->activePhysicalSeq = seq;
    ++slot->activePhysicalThreads;
    return DiskPageOpStatus::kStart;
}

void DiskWriteBehindCore::endFlush(std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq,
    StagedDiskPage const* page, bool written, bool permanentFailure, bool keepPendingQueueOp) noexcept
{
    assert(slot != nullptr);
    std::shared_ptr<StagedDiskPage> released;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        assert(slot->activePhysicalThreads > 0);
        if (keepPendingQueueOp)
        {
            ++slot->pendingFlushQueueOps;
        }
        --slot->activePhysicalThreads;
        if (slot->activePhysicalThreads == 0)
        {
            slot->activePhysicalSeq = 0;
        }
        bool const fileRetired
            = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
        if (!slot->erased && !slot->retiring && !fileRetired && slot->stagedPage.get() == page
            && slot->stagedSeq == seq)
        {
            if (written)
            {
                ssize_t const flushBytes = static_cast<ssize_t>(slot->stagedPage->size());
                uint64_t const startOrder = slot->activeWriteStartOrder;
                released = std::move(slot->stagedPage);
                slot->stagedSeq = 0;
                slot->flushPermanentlyFailed = false;
                if (seq == slot->latestSeq && slot->state == DiskPageState::kStaged)
                {
                    bool const emergencyHadFailure = isEmergencyFailedLocked(slot->key, slot->fileHandle.get());
                    if (emergencyHadFailure)
                    {
                        static_cast<void>(tryClearEmergencyFailureKeyLocked(
                            slot->key, slot->fileHandle.get(), seq, startOrder, flushBytes, /*isTrackedWrite=*/true));
                    }
                    bool const emergencyStillFailed = isEmergencyFailedLocked(slot->key, slot->fileHandle.get());
                    bool const slotFailureBlocks
                        = (slot->failedSubmitOrder != 0
                              && (seq <= slot->failedSubmitOrder || startOrder == 0 || startOrder <= slot->failedOrder))
                        || !extentCoversFailure(slot->failedExtentBytes, flushBytes);
                    if (!emergencyStillFailed && !slotFailureBlocks)
                    {
                        slot->failedSubmitOrder = 0;
                        slot->failedOrder = 0;
                        slot->failedExtentBytes = 0;
                        setSlotStateCounters(*slot, DiskPageState::kOnDisk, mStagedPages, mFailedPages);
                        slot->retainedFailureReported = false;
                    }
                    else
                    {
                        if (slot->failedSubmitOrder != 0 && seq <= slot->failedSubmitOrder)
                        {
                            slot->failedOrder = std::max(slot->failedOrder, nextOrderSeq());
                        }
                        setSlotStateCounters(*slot, DiskPageState::kFailed, mStagedPages, mFailedPages);
                    }
                }
            }
            else if (permanentFailure)
            {
                // Keep slot->stagedPage intact so subsequent reads still receive the complete new copy.
                slot->flushPermanentlyFailed = true;
                ++mFlushPermanentFailures;
            }
        }
        auto it = mPages.find(slot->key);
        if (it != mPages.end() && it->second.get() == slot.get())
        {
            maybeGcSlotLocked(it);
        }
        mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
        mPageCv.notify_all();
    }
    released.reset();
    notifyStateChange();
}

DiskReadBeginStatus DiskWriteBehindCore::tryBeginReadTask(int fd, ssize_t pos, DiskReadTaskPin& pin,
    std::shared_ptr<StagedDiskPage>& stagedOut, uint64_t& observedEpochOut, uint64_t preResolvedFileGeneration,
    std::shared_ptr<DiskFileHandle> const& preResolvedFileHandle, ssize_t readBytes) noexcept
{
    bool const preRetired
        = preResolvedFileHandle != nullptr && preResolvedFileHandle->retired.load(std::memory_order_acquire);
    if (pin.singlePiece && !preRetired && !hasTrackedState())
    {
        pin.kind = DiskReadTaskPin::Kind::kDiskUntracked;
        return DiskReadBeginStatus::kReadFromDisk;
    }
    if (!hasTrackedState())
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (pin.kind == DiskReadTaskPin::Kind::kUnpinned)
        {
            if (!preRetired && !hasTrackedState())
            {
                pin.kind = DiskReadTaskPin::Kind::kDiskUntracked;
                return DiskReadBeginStatus::kReadFromDisk;
            }
        }
        else if (pin.kind == DiskReadTaskPin::Kind::kDiskUntracked || pin.kind == DiskReadTaskPin::Kind::kDiskPinned)
        {
            return DiskReadBeginStatus::kReadFromDisk;
        }
        else if (pin.kind == DiskReadTaskPin::Kind::kStaged)
        {
            stagedOut = pin.stagedPage;
            return DiskReadBeginStatus::kServeFromStaged;
        }
        else if (pin.kind == DiskReadTaskPin::Kind::kFailed)
        {
            return DiskReadBeginStatus::kFailed;
        }
    }

    uint64_t fileGen = preResolvedFileGeneration;
    std::shared_ptr<DiskFileHandle> resolvedHandle = preResolvedFileHandle;
    if (resolvedHandle == nullptr)
    {
        resolvedHandle = resolveFileHandle(fd);
    }
    if (fileGen == 0 && resolvedHandle != nullptr)
    {
        fileGen = resolvedHandle->fileGeneration;
    }
    if (resolvedHandle != nullptr && resolvedHandle->fileGeneration != fileGen)
    {
        resolvedHandle.reset();
    }
    if (preResolvedFileGeneration == 0 && pin.singlePiece)
    {
        bool const retired = resolvedHandle != nullptr && resolvedHandle->retired.load(std::memory_order_acquire);
        std::shared_ptr<DiskWriteBehindInstance> const inst
            = resolvedHandle != nullptr ? resolvedHandle->instance : nullptr;
        if (!retired && isCleanZeroQuotaInstance(inst))
        {
            pin.kind = DiskReadTaskPin::Kind::kDiskUntracked;
            return DiskReadBeginStatus::kReadFromDisk;
        }
    }
    DiskPageKey const key{fd, fileGen, pos};
    char const* rejectReason = nullptr;
    uint64_t rejectCount = 0;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        switch (pin.kind)
        {
        case DiskReadTaskPin::Kind::kDiskUntracked:
        case DiskReadTaskPin::Kind::kDiskPinned: return DiskReadBeginStatus::kReadFromDisk;
        case DiskReadTaskPin::Kind::kStaged: stagedOut = pin.stagedPage; return DiskReadBeginStatus::kServeFromStaged;
        case DiskReadTaskPin::Kind::kFailed: return DiskReadBeginStatus::kFailed;
        case DiskReadTaskPin::Kind::kUnpinned: break;
        }

        if (resolvedHandle != nullptr && resolvedHandle->retired.load(std::memory_order_acquire))
        {
            rejectCount = ++mRejectedFailedReads;
            rejectReason = "file_retired";
            pin.kind = DiskReadTaskPin::Kind::kFailed;
        }
        else if (isEmergencyFailedLocked(key, resolvedHandle.get()))
        {
            auto it = mPages.find(key);
            if (it != mPages.end())
            {
                auto const& slot = it->second;
                bool const slotFileRetired
                    = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
                if (!slot->retiring && !slot->erased && !slotFileRetired)
                {
                    if (slot->state == DiskPageState::kStaged
                        && isStagedPageReadableLocked(*slot, resolvedHandle.get(), readBytes))
                    {
                        pin.kind = DiskReadTaskPin::Kind::kStaged;
                        pin.stagedPage = slot->stagedPage;
                        stagedOut = pin.stagedPage;
                        return DiskReadBeginStatus::kServeFromStaged;
                    }
                    if (slot->state == DiskPageState::kStaging || slot->state == DiskPageState::kDirectWriting)
                    {
                        observedEpochOut = mStateEpoch.load(std::memory_order_acquire);
                        return DiskReadBeginStatus::kWaitOlder;
                    }
                }
            }
            rejectCount = ++mRejectedFailedReads;
            rejectReason = "emergency_failed";
            pin.kind = DiskReadTaskPin::Kind::kFailed;
        }
        else
        {
            auto it = mPages.find(key);
            if (it == mPages.end())
            {
                pin.kind = DiskReadTaskPin::Kind::kDiskUntracked;
                return DiskReadBeginStatus::kReadFromDisk;
            }
            auto const& slot = it->second;
            bool const slotFileRetired
                = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
            if (slot->retiring || slot->erased || slotFileRetired)
            {
                rejectCount = ++mRejectedFailedReads;
                rejectReason = slotFileRetired ? "file_retired" : "slot_retiring";
                pin.kind = DiskReadTaskPin::Kind::kFailed;
            }
            else
            {
                switch (slot->state)
                {
                case DiskPageState::kStaged:
                    if (!isStagedPageReadableLocked(*slot, resolvedHandle.get(), readBytes))
                    {
                        rejectCount = ++mRejectedFailedReads;
                        rejectReason = slot->stagedPage == nullptr ? "staged_page_missing" : "staged_short_extent";
                        pin.kind = DiskReadTaskPin::Kind::kFailed;
                        break;
                    }
                    pin.kind = DiskReadTaskPin::Kind::kStaged;
                    pin.stagedPage = slot->stagedPage;
                    stagedOut = pin.stagedPage;
                    return DiskReadBeginStatus::kServeFromStaged;
                case DiskPageState::kFailed:
                    rejectCount = ++mRejectedFailedReads;
                    rejectReason = "page_failed";
                    pin.kind = DiskReadTaskPin::Kind::kFailed;
                    break;
                case DiskPageState::kStaging:
                case DiskPageState::kDirectWriting:
                    observedEpochOut = mStateEpoch.load(std::memory_order_acquire);
                    return DiskReadBeginStatus::kWaitOlder;
                case DiskPageState::kOnDisk:
                    if (slot->activePhysicalThreads > 0 || slot->activeFailedUntrackedWriters > 0)
                    {
                        observedEpochOut = mStateEpoch.load(std::memory_order_acquire);
                        return DiskReadBeginStatus::kWaitOlder;
                    }
                    ++slot->activeReaders;
                    pin.kind = DiskReadTaskPin::Kind::kDiskPinned;
                    pin.pinnedSlot = slot;
                    return DiskReadBeginStatus::kReadFromDisk;
                }
            }
        }
    }
    if (rejectReason != nullptr)
    {
        logRejectedDiskRead("tryBeginReadTask", fd, fileGen, pos, rejectReason, rejectCount);
    }
    return DiskReadBeginStatus::kFailed;
}

void DiskWriteBehindCore::endReadTaskPiece(DiskReadTaskPin& pin) noexcept
{
    if (pin.singlePiece && pin.kind == DiskReadTaskPin::Kind::kDiskUntracked)
    {
        pin.remainingPieces = 0;
        return;
    }
    std::shared_ptr<StagedDiskPage> releasedStaged;
    bool stateChanged = false;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (pin.remainingPieces > 0)
        {
            --pin.remainingPieces;
        }
        if (pin.remainingPieces == 0)
        {
            if (pin.kind == DiskReadTaskPin::Kind::kDiskPinned && pin.pinnedSlot != nullptr)
            {
                assert(pin.pinnedSlot->activeReaders > 0);
                --pin.pinnedSlot->activeReaders;
                auto it = mPages.find(pin.pinnedSlot->key);
                if (it != mPages.end() && it->second.get() == pin.pinnedSlot.get())
                {
                    maybeGcSlotLocked(it);
                }
                pin.pinnedSlot.reset();
                mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
                mPageCv.notify_all();
                stateChanged = true;
            }
            releasedStaged = std::move(pin.stagedPage);
        }
    }
    releasedStaged.reset();
    if (stateChanged)
    {
        notifyStateChange();
    }
}

void DiskWriteBehindCore::recordUntrackedWriteFailure(int fd, uint64_t fileGeneration, ssize_t pos,
    uint64_t submitOrder, DiskUntrackedFailurePin* pinOut, bool isRepeatPiece, ssize_t writeBytes,
    std::shared_ptr<DiskFileHandle> const& preHandle) noexcept
{
    std::shared_ptr<DiskFileHandle> resolvedHandle = preHandle;
    if (resolvedHandle == nullptr)
    {
        resolvedHandle = resolveFileHandle(fd);
    }
    uint64_t const resolvedGen = resolvedHandle != nullptr ? resolvedHandle->fileGeneration : 0;
    std::shared_ptr<DiskWriteBehindInstance> resolvedInst
        = resolvedHandle != nullptr ? resolvedHandle->instance : nullptr;
    if (fileGeneration == 0 && resolvedGen != 0)
    {
        fileGeneration = resolvedGen;
    }
    if (fileGeneration != 0
        && (resolvedHandle == nullptr || resolvedGen != fileGeneration
            || resolvedHandle->retired.load(std::memory_order_acquire)))
    {
        // File generation has already been retired or unregistered; do not insert a zombie failure slot.
        return;
    }
    if (resolvedGen != fileGeneration)
    {
        resolvedInst.reset();
        resolvedHandle.reset();
    }

    uint64_t const failOrder = nextOrderSeq();
    uint64_t const effectiveSubmitOrder = submitOrder != 0 ? submitOrder : failOrder;
    DiskPageKey const key{fd, fileGeneration, pos};
    std::shared_ptr<DiskPageSlotState> preallocSlot;
    if (!consumeFailureRecordAllocFailureForTesting())
    {
        try
        {
            preallocSlot = std::make_shared<DiskPageSlotState>();
        }
        catch (...)
        {
        }
    }
    std::shared_ptr<StagedDiskPage> released;
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (resolvedHandle != nullptr && resolvedHandle->retired.load(std::memory_order_acquire))
        {
            // Re-checked under mPageMutex so retirement and discardPages strictly serialize with slot insertion.
            return;
        }
        auto it = mPages.find(key);
        if (it != mPages.end())
        {
            auto& slot = it->second;
            bool const slotFileRetired
                = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
            if (slotFileRetired)
            {
                return;
            }
            if (pinOut != nullptr && pinOut->slot == nullptr && !pinOut->emergency)
            {
                ++slot->activeFailedUntrackedWriters;
                pinOut->slot = slot;
                changed = true;
            }
            if (!slot->retiring)
            {
                slot->failedOrder = std::max(slot->failedOrder, failOrder);
                mergeFailedExtent(slot->failedExtentBytes, writeBytes);
                if (isRepeatPiece)
                {
                    if (slot->state == DiskPageState::kFailed)
                    {
                        slot->failedSubmitOrder = std::max(slot->failedSubmitOrder, effectiveSubmitOrder);
                    }
                }
                else if (effectiveSubmitOrder >= slot->latestSeq && slot->state != DiskPageState::kStaged
                    && (slot->state != DiskPageState::kFailed || effectiveSubmitOrder > slot->failedSubmitOrder))
                {
                    released = std::move(slot->stagedPage);
                    slot->latestSeq = effectiveSubmitOrder;
                    slot->stagedSeq = 0;
                    slot->flushPermanentlyFailed = false;
                    slot->failedSubmitOrder = std::max(slot->failedSubmitOrder, effectiveSubmitOrder);
                    setSlotStateCounters(*slot, DiskPageState::kFailed, mStagedPages, mFailedPages);
                    slot->retainedFailureReported = false;
                    changed = true;
                }
            }
        }
        else
        {
            try
            {
                if (preallocSlot == nullptr)
                {
                    throw std::bad_alloc();
                }
                auto slot = std::move(preallocSlot);
                slot->key = key;
                slot->ownerInstance = resolvedInst;
                slot->fileHandle = resolvedHandle;
                slot->latestSeq = effectiveSubmitOrder;
                slot->failedSubmitOrder = effectiveSubmitOrder;
                slot->failedOrder = failOrder;
                slot->failedExtentBytes = writeBytes < 0 ? -1 : writeBytes;
                slot->retainedFailureReported = false;
                if (pinOut != nullptr && pinOut->slot == nullptr && !pinOut->emergency)
                {
                    slot->activeFailedUntrackedWriters = 1;
                    pinOut->slot = slot;
                }
                auto [insertedIt, inserted] = mPages.emplace(key, std::move(slot));
                (void) inserted;
                setSlotStateCounters(*insertedIt->second, DiskPageState::kFailed, mStagedPages, mFailedPages);
                if (resolvedInst != nullptr)
                {
                    resolvedInst->trackedSlots.fetch_add(1, std::memory_order_release);
                }
                mTrackedPages.store(mPages.size(), std::memory_order_release);
                changed = true;
            }
            catch (...)
            {
                if (pinOut != nullptr)
                {
                    pinOut->slot.reset();
                }
                bool const pinActive = (pinOut != nullptr && pinOut->slot == nullptr && !pinOut->emergency);
                recordEmergencyFailureLocked(
                    key, resolvedHandle.get(), effectiveSubmitOrder, failOrder, writeBytes, pinOut);
                if (pinActive)
                {
                    pinOut->emergency = true;
                    if (pinOut->emergencyOnDetail || pinOut->emergencyOnOverflow || pinOut->emergencyUnalignedOverflow)
                    {
                        pinOut->emergencyFileHandle = resolvedHandle;
                    }
                }
                changed = true;
                try
                {
                    TLLM_LOG_ERROR(
                        "[kvCacheManagerV2Utils] failed to allocate slot for failed disk write; recorded in "
                        "fail-closed fallback\n");
                }
                catch (...)
                {
                }
            }
        }
        if (changed)
        {
            mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
            mPageCv.notify_all();
        }
    }
    released.reset();
    if (changed)
    {
        notifyStateChange();
    }
}

void DiskWriteBehindCore::endUntrackedWriteFailure(
    int fd, uint64_t fileGeneration, ssize_t pos, DiskUntrackedFailurePin& pin) noexcept
{
    if (pin.slot == nullptr && !pin.emergency)
    {
        return;
    }

    uint64_t const doneOrder = nextOrderSeq();
    if (pin.emergency && fileGeneration == 0)
    {
        if (pin.emergencyFileHandle != nullptr)
        {
            fileGeneration = pin.emergencyFileHandle->fileGeneration;
        }
        else
        {
            uint64_t resolvedGen = 0;
            std::shared_ptr<DiskWriteBehindInstance> resolvedInst;
            resolveFile(fd, resolvedGen, resolvedInst);
            if (resolvedGen != 0)
            {
                fileGeneration = resolvedGen;
            }
        }
    }
    DiskPageKey const key{fd, fileGeneration, pos};
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (pin.slot != nullptr)
        {
            assert(pin.slot->activeFailedUntrackedWriters > 0);
            --pin.slot->activeFailedUntrackedWriters;
            pin.slot->failedOrder = std::max(pin.slot->failedOrder, doneOrder);
            auto it = mPages.find(pin.slot->key);
            if (it != mPages.end() && it->second.get() == pin.slot.get())
            {
                maybeGcSlotLocked(it);
            }
            pin.slot.reset();
        }
        else if (pin.emergency)
        {
            if (pin.emergencyFileHandle != nullptr)
            {
                auto* handle = pin.emergencyFileHandle.get();
                if (pin.emergencyOnDetail)
                {
                    if (auto* d = findEmergencySlotDetailLocked(*handle, pin.emergencySlotIdx); d != nullptr)
                    {
                        if (d->activeWriters > 0)
                        {
                            --d->activeWriters;
                        }
                        d->failedOrder = std::max(d->failedOrder, doneOrder);
                    }
                }
                else if (pin.emergencyOnOverflow)
                {
                    if (handle->activeOverflowEmergencyWriters > 0)
                    {
                        --handle->activeOverflowEmergencyWriters;
                    }
                }
                else if (pin.emergencyUnalignedOverflow)
                {
                    if (handle->activeUnalignedOverflowWriters > 0)
                    {
                        --handle->activeUnalignedOverflowWriters;
                    }
                }
                pin.emergencyFileHandle.reset();
            }
            else if (pin.emergencyUnregisteredOverflow)
            {
                if (mActiveUnregisteredOverflowWriters > 0)
                {
                    --mActiveUnregisteredOverflowWriters;
                }
            }
            else
            {
                for (size_t i = 0; i < mEmergencyFailedCount; ++i)
                {
                    if (mEmergencyFailed[i].key == key)
                    {
                        if (mEmergencyFailed[i].activeFailedUntrackedWriters > 0)
                        {
                            --mEmergencyFailed[i].activeFailedUntrackedWriters;
                        }
                        mEmergencyFailed[i].failedOrder = std::max(mEmergencyFailed[i].failedOrder, doneOrder);
                        break;
                    }
                }
            }
            pin.emergency = false;
            pin.emergencyOnDetail = false;
            pin.emergencyOnOverflow = false;
            pin.emergencyUnalignedOverflow = false;
            pin.emergencyUnregisteredOverflow = false;
            pin.emergencySlotIdx = 0;
        }
        mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
        mPageCv.notify_all();
    }
    notifyStateChange();
}

void DiskWriteBehindCore::clearUntrackedWriteFailure(int fd, uint64_t fileGeneration, ssize_t pos, uint64_t submitOrder,
    uint64_t startOrder, ssize_t writeBytes, std::shared_ptr<DiskFileHandle> const& preHandle) noexcept
{
    if (!hasFailureState() || submitOrder == 0)
    {
        return;
    }

    std::shared_ptr<DiskFileHandle> resolvedHandle = preHandle;
    if (resolvedHandle == nullptr)
    {
        resolvedHandle = resolveFileHandle(fd);
    }
    uint64_t const resolvedGen = resolvedHandle != nullptr ? resolvedHandle->fileGeneration : 0;
    if (fileGeneration == 0 && resolvedGen != 0)
    {
        fileGeneration = resolvedGen;
    }
    if (resolvedHandle != nullptr && resolvedHandle->fileGeneration != fileGeneration)
    {
        resolvedHandle.reset();
    }

    DiskPageKey const key{fd, fileGeneration, pos};
    bool cleared = false;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (tryClearEmergencyFailureKeyLocked(
                key, resolvedHandle.get(), submitOrder, startOrder, writeBytes, /*isTrackedWrite=*/false))
        {
            cleared = true;
        }

        auto it = mPages.find(key);
        if (it != mPages.end())
        {
            auto& slot = it->second;
            if (!slot->retiring && slot->state == DiskPageState::kFailed)
            {
                if (submitOrder <= slot->failedSubmitOrder)
                {
                    slot->failedOrder = std::max(slot->failedOrder, nextOrderSeq());
                }
                else if (startOrder != 0 && submitOrder >= slot->latestSeq && slot->activePhysicalThreads == 0
                    && slot->activeReaders == 0 && slot->activeFailedUntrackedWriters == 0
                    && !hasActiveEmergencyWritersLocked(key, resolvedHandle.get()) && slot->stagedPage == nullptr
                    && startOrder > slot->failedOrder && extentCoversFailure(slot->failedExtentBytes, writeBytes)
                    && !isEmergencyFailedLocked(key, resolvedHandle.get()))
                {
                    slot->latestSeq = submitOrder;
                    slot->failedSubmitOrder = 0;
                    slot->failedOrder = 0;
                    slot->failedExtentBytes = 0;
                    slot->flushPermanentlyFailed = false;
                    slot->retainedFailureReported = false;
                    setSlotStateCounters(*slot, DiskPageState::kOnDisk, mStagedPages, mFailedPages);
                    maybeGcSlotLocked(it);
                    cleared = true;
                }
            }
        }

        if (cleared)
        {
            mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
            mPageCv.notify_all();
        }
    }
    if (cleared)
    {
        notifyStateChange();
    }
}

bool DiskWriteBehindCore::checkUntrackedReadAllowed(
    int fd, ssize_t pos, uint64_t fileGeneration, std::shared_ptr<DiskFileHandle> const& preHandle) noexcept
{
    if (mFailedPages.load(std::memory_order_acquire) == 0 && !mHasEmergencyFailure.load(std::memory_order_acquire))
    {
        return true;
    }

    std::shared_ptr<DiskFileHandle> resolvedHandle = preHandle;
    if (resolvedHandle == nullptr)
    {
        resolvedHandle = resolveFileHandle(fd);
    }
    uint64_t const resolvedGen = resolvedHandle != nullptr ? resolvedHandle->fileGeneration : 0;
    if (fileGeneration == 0 && resolvedGen != 0)
    {
        fileGeneration = resolvedGen;
    }
    if (resolvedHandle != nullptr && resolvedHandle->fileGeneration != fileGeneration)
    {
        resolvedHandle.reset();
    }
    if (resolvedHandle != nullptr && resolvedHandle->retired.load(std::memory_order_acquire))
    {
        return false;
    }
    if (resolvedHandle != nullptr && resolvedHandle->trackedFailedSlots.load(std::memory_order_acquire) == 0
        && !resolvedHandle->hasEmergencyFailures.load(std::memory_order_acquire))
    {
        return true;
    }
    DiskPageKey const key{fd, fileGeneration, pos};
    char const* rejectReason = nullptr;
    uint64_t rejectCount = 0;
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (resolvedHandle != nullptr && resolvedHandle->retired.load(std::memory_order_acquire))
        {
            rejectCount = ++mRejectedFailedReads;
            rejectReason = "file_retired";
        }
        else if (isEmergencyFailedLocked(key, resolvedHandle.get()))
        {
            rejectCount = ++mRejectedFailedReads;
            rejectReason = "emergency_failed";
        }
        else
        {
            auto it = mPages.find(key);
            if (it != mPages.end())
            {
                bool const slotFileRetired = it->second->fileHandle != nullptr
                    && it->second->fileHandle->retired.load(std::memory_order_acquire);
                if (it->second->retiring || slotFileRetired || it->second->state == DiskPageState::kFailed)
                {
                    rejectCount = ++mRejectedFailedReads;
                    rejectReason
                        = slotFileRetired ? "file_retired" : (it->second->retiring ? "slot_retiring" : "page_failed");
                }
            }
        }
    }
    if (rejectReason != nullptr)
    {
        logRejectedDiskRead("checkUntrackedReadAllowed", fd, fileGeneration, pos, rejectReason, rejectCount);
        return false;
    }
    return true;
}

void DiskWriteBehindCore::waitSlotWritable(std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq) noexcept
{
    if (slot == nullptr)
    {
        return;
    }
    std::unique_lock<std::mutex> lock(mPageMutex);
    mPageCv.wait(lock,
        [&]()
        {
            bool const fileRetired
                = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
            if (seq == 0 || slot->erased || slot->retiring || fileRetired || seq < slot->latestSeq)
            {
                return true;
            }
            return slot->activeReaders == 0 && slot->activeFailedUntrackedWriters == 0
                && !hasActiveEmergencyWritersLocked(slot->key, slot->fileHandle.get())
                && (slot->activePhysicalThreads == 0 || slot->activePhysicalSeq == seq);
        });
}

void DiskWriteBehindCore::waitSlotReadable(int fd, ssize_t pos) noexcept
{
    if (!hasTrackedState())
    {
        return;
    }
    auto handle = resolveFileHandle(fd);
    uint64_t const fileGen = handle != nullptr ? handle->fileGeneration : 0;
    if (handle != nullptr && handle->retired.load(std::memory_order_acquire))
    {
        return;
    }
    DiskPageKey const key{fd, fileGen, pos};
    std::unique_lock<std::mutex> lock(mPageMutex);
    mPageCv.wait(lock,
        [&]()
        {
            if (handle != nullptr && handle->retired.load(std::memory_order_acquire))
            {
                return true;
            }
            auto it = mPages.find(key);
            if (isEmergencyFailedLocked(key, handle.get()))
            {
                if (it != mPages.end())
                {
                    auto const& slot = it->second;
                    bool const fileRetired
                        = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
                    if (!slot->retiring && !slot->erased && !fileRetired
                        && (slot->state == DiskPageState::kStaging || slot->state == DiskPageState::kDirectWriting))
                    {
                        return false;
                    }
                }
                return true;
            }
            if (it == mPages.end())
            {
                return true;
            }
            auto const& slot = it->second;
            bool const fileRetired
                = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
            return slot->retiring || slot->erased || fileRetired || slot->state == DiskPageState::kStaged
                || slot->state == DiskPageState::kFailed
                || (slot->state == DiskPageState::kOnDisk && slot->activePhysicalThreads == 0
                    && slot->activeFailedUntrackedWriters == 0);
        });
}

bool DiskWriteBehindCore::readPageSync(int fd, ssize_t pos, void* dst, ssize_t numBytes,
    std::shared_ptr<DiskFileHandle> const& preResolvedHandle, bool leaseHeld, uint64_t fileGeneration) noexcept
{
    std::shared_ptr<DiskFileHandle> handle
        = leaseHeld ? preResolvedHandle : (preResolvedHandle != nullptr ? preResolvedHandle : resolveFileHandle(fd));
    if (fileGeneration != 0 && (handle == nullptr || handle->fileGeneration != fileGeneration))
    {
        return false;
    }
    DiskFileOpLease opLease;
    if (handle != nullptr)
    {
        if (leaseHeld)
        {
            if (handle->retired.load(std::memory_order_acquire))
            {
                return false;
            }
        }
        else
        {
            opLease = DiskFileOpLease::tryAcquire(handle);
            if (!opLease)
            {
                return false;
            }
        }
    }
    if (!hasTrackedState())
    {
        return diskReadAll(fd, pos, dst, numBytes);
    }

    uint64_t const fileGen = handle != nullptr ? handle->fileGeneration : fileGeneration;
    std::shared_ptr<DiskWriteBehindInstance> const inst = handle != nullptr ? handle->instance : nullptr;
    if (inst != nullptr && inst->effectiveLimit.load(std::memory_order_acquire) == 0
        && inst->trackedSlots.load(std::memory_order_acquire) == 0
        && !mHasEmergencyFailure.load(std::memory_order_acquire))
    {
        return diskReadAll(fd, pos, dst, numBytes);
    }
    DiskPageKey const key{fd, fileGen, pos};

    std::shared_ptr<StagedDiskPage> staged;
    std::shared_ptr<DiskPageSlotState> pinned;
    char const* rejectReason = nullptr;
    uint64_t rejectCount = 0;
    {
        std::unique_lock<std::mutex> lock(mPageMutex);
        for (;;)
        {
            if (handle != nullptr && handle->retired.load(std::memory_order_acquire))
            {
                rejectCount = ++mRejectedFailedReads;
                rejectReason = "file_retired";
                break;
            }
            auto it = mPages.find(key);
            if (isEmergencyFailedLocked(key, handle.get()))
            {
                if (it != mPages.end())
                {
                    auto const& slot = it->second;
                    bool const slotFileRetired
                        = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
                    if (!slot->retiring && !slot->erased && !slotFileRetired)
                    {
                        if (slot->state == DiskPageState::kStaging || slot->state == DiskPageState::kDirectWriting)
                        {
                            mPageCv.wait(lock);
                            continue;
                        }
                        if (slot->state == DiskPageState::kStaged
                            && isStagedPageReadableLocked(*slot, handle.get(), numBytes))
                        {
                            staged = slot->stagedPage;
                            break;
                        }
                    }
                }
                rejectCount = ++mRejectedFailedReads;
                rejectReason = "emergency_failed";
                break;
            }
            if (it == mPages.end())
            {
                break;
            }
            auto const& slot = it->second;
            bool const slotFileRetired
                = slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire);
            if (slot->retiring || slot->erased || slotFileRetired)
            {
                rejectCount = ++mRejectedFailedReads;
                rejectReason = slotFileRetired ? "file_retired" : "slot_retiring";
                break;
            }
            // Wait only for already-activated writes; never block on enqueuedWrites, which may belong to a later
            // write queued behind this read callback on the same CUDA stream.
            if (slot->state == DiskPageState::kStaging || slot->state == DiskPageState::kDirectWriting)
            {
                mPageCv.wait(lock);
                continue;
            }
            if (slot->state == DiskPageState::kStaged)
            {
                if (!isStagedPageReadableLocked(*slot, handle.get(), numBytes))
                {
                    rejectCount = ++mRejectedFailedReads;
                    rejectReason = slot->stagedPage == nullptr ? "staged_page_missing" : "staged_short_extent";
                    break;
                }
                staged = slot->stagedPage;
                break;
            }
            if (slot->state == DiskPageState::kFailed)
            {
                rejectCount = ++mRejectedFailedReads;
                rejectReason = "page_failed";
                break;
            }
            if (slot->activePhysicalThreads > 0 || slot->activeFailedUntrackedWriters > 0)
            {
                mPageCv.wait(lock);
                continue;
            }
            ++slot->activeReaders;
            pinned = slot;
            break;
        }
    }
    if (rejectReason != nullptr)
    {
        logRejectedDiskRead("readPageSync", fd, fileGen, pos, rejectReason, rejectCount);
        return false;
    }

    if (staged != nullptr)
    {
        assert(static_cast<ssize_t>(staged->size()) >= numBytes);
        std::memcpy(dst, staged->data(), static_cast<size_t>(numBytes));
        staged.reset();
        return true;
    }

    bool const ok = diskReadAll(fd, pos, dst, numBytes);
    if (pinned != nullptr)
    {
        {
            std::lock_guard<std::mutex> lock(mPageMutex);
            assert(pinned->activeReaders > 0);
            --pinned->activeReaders;
            auto it = mPages.find(pinned->key);
            if (it != mPages.end() && it->second.get() == pinned.get())
            {
                maybeGcSlotLocked(it);
            }
            mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
            mPageCv.notify_all();
        }
        notifyStateChange();
    }
    return ok;
}

bool DiskWriteBehindCore::writePageSync(std::shared_ptr<DiskPageSlotState> const& slot, int fd, uint64_t fileGeneration,
    ssize_t pos, void const* src, ssize_t numBytes, uint64_t submitOrder,
    std::shared_ptr<DiskFileHandle> const& preResolvedHandle, bool leaseHeld) noexcept
{
    std::shared_ptr<DiskFileHandle> opHandle = preResolvedHandle != nullptr
        ? preResolvedHandle
        : ((slot != nullptr && slot->fileHandle != nullptr) ? slot->fileHandle
                                                            : (leaseHeld ? nullptr : resolveFileHandle(fd)));
    if (opHandle != nullptr && fileGeneration != 0 && opHandle->fileGeneration != fileGeneration)
    {
        if (leaseHeld || preResolvedHandle != nullptr)
        {
            if (slot != nullptr)
            {
                cancelPreparedWrite(slot, /*markFailed=*/false, submitOrder, numBytes);
            }
            return false;
        }
        opHandle.reset();
    }
    DiskFileOpLease opLease;
    if (opHandle != nullptr)
    {
        if (leaseHeld)
        {
            if (opHandle->retired.load(std::memory_order_acquire))
            {
                if (slot != nullptr)
                {
                    cancelPreparedWrite(slot, /*markFailed=*/false, submitOrder, numBytes);
                }
                return false;
            }
        }
        else
        {
            opLease = DiskFileOpLease::tryAcquire(opHandle);
            if (!opLease)
            {
                if (slot != nullptr)
                {
                    cancelPreparedWrite(slot, /*markFailed=*/false, submitOrder, numBytes);
                }
                return false;
            }
        }
    }
    if (slot == nullptr && !hasTrackedState())
    {
        bool const ok = !takeInjectedDiskWriteFailure() && diskWriteAll(fd, pos, src, numBytes);
        if (!ok)
        {
            recordUntrackedWriteFailure(fd, fileGeneration, pos, submitOrder, nullptr, /*isRepeatPiece=*/false,
                numBytes, leaseHeld ? nullptr : opHandle);
        }
        return ok;
    }

    uint64_t const effFileGen = (fileGeneration != 0)
        ? fileGeneration
        : (slot != nullptr ? slot->key.fileGeneration : (opHandle != nullptr ? opHandle->fileGeneration : 0));
    if (isUnrepairableEmergencySlot(fd, effFileGen, pos, opHandle.get()))
    {
        if (slot != nullptr)
        {
            cancelPreparedWrite(slot, /*markFailed=*/false, submitOrder, numBytes);
        }
        return false;
    }

    std::shared_ptr<DiskPageSlotState> activeSlot = slot;
    if (activeSlot == nullptr)
    {
        std::shared_ptr<DiskFileHandle> resolvedHandle = opHandle;
        std::shared_ptr<DiskWriteBehindInstance> resolvedInst
            = resolvedHandle != nullptr ? resolvedHandle->instance : nullptr;
        fileGeneration = effFileGen;
        // Tracked state exists elsewhere; check whether this specific key has an entry or emergency failure.
        DiskPageKey const key{fd, fileGeneration, pos};
        std::lock_guard<std::mutex> lock(mPageMutex);
        if (resolvedHandle != nullptr && resolvedHandle->retired.load(std::memory_order_acquire))
        {
            return false;
        }
        if (isUnrepairableEmergencySlotLocked(key, resolvedHandle.get()))
        {
            return false;
        }
        auto it = mPages.find(key);
        if (it != mPages.end())
        {
            auto const& found = it->second;
            bool const slotFileRetired
                = found->fileHandle != nullptr && found->fileHandle->retired.load(std::memory_order_acquire);
            if (found->retiring.load(std::memory_order_acquire) || found->erased.load(std::memory_order_acquire)
                || slotFileRetired)
            {
                return false;
            }
            activeSlot = found;
            ++activeSlot->enqueuedWrites;
        }
        else if (isEmergencyFailedLocked(key, resolvedHandle.get()))
        {
            try
            {
                auto newSlot = std::make_shared<DiskPageSlotState>();
                newSlot->key = key;
                newSlot->ownerInstance = resolvedInst;
                newSlot->fileHandle = resolvedHandle;
                newSlot->enqueuedWrites = 1;
                mPages.emplace(key, newSlot);
                if (resolvedInst != nullptr)
                {
                    resolvedInst->trackedSlots.fetch_add(1, std::memory_order_release);
                }
                mTrackedPages.store(mPages.size(), std::memory_order_release);
                activeSlot = std::move(newSlot);
            }
            catch (...)
            {
                // Stay fail-closed in emergency tracking if slot allocation still fails under OOM.
            }
        }
    }
    if (activeSlot == nullptr)
    {
        uint64_t const startOrder = nextOrderSeq();
        bool const ok = !takeInjectedDiskWriteFailure() && diskWriteAll(fd, pos, src, numBytes);
        if (ok)
        {
            if (submitOrder != 0 && hasFailureStateForFile(opHandle.get()))
            {
                clearUntrackedWriteFailure(fd, fileGeneration, pos, submitOrder, startOrder, numBytes, opHandle);
            }
        }
        else
        {
            recordUntrackedWriteFailure(fd, fileGeneration, pos, submitOrder, nullptr, /*isRepeatPiece=*/false,
                numBytes, leaseHeld ? nullptr : opHandle);
        }
        return ok;
    }

    uint64_t const seq = activateDirectWrite(activeSlot, /*piecesPerTask=*/1, submitOrder, numBytes);
    if (seq == 0)
    {
        return !activeSlot->erased.load(std::memory_order_acquire)
            && !activeSlot->retiring.load(std::memory_order_acquire)
            && !(activeSlot->fileHandle != nullptr && activeSlot->fileHandle->retired.load(std::memory_order_acquire));
    }
    for (;;)
    {
        uint64_t observedEpoch = 0;
        DiskPageOpStatus const status = tryBeginDirectWritePiece(activeSlot, seq, observedEpoch);
        if (status == DiskPageOpStatus::kSuperseded)
        {
            endDirectWritePiece(activeSlot, seq, /*pieceOk=*/true, /*ranPhysical=*/false);
            return !activeSlot->erased.load(std::memory_order_acquire)
                && !activeSlot->retiring.load(std::memory_order_acquire)
                && !(activeSlot->fileHandle != nullptr
                    && activeSlot->fileHandle->retired.load(std::memory_order_acquire));
        }
        if (status == DiskPageOpStatus::kStart)
        {
            break;
        }
        waitSlotWritable(activeSlot, seq);
    }

    invokePhysicalWriteHook(fd, pos, seq, /*isFlush=*/false);
    bool const ok = !takeInjectedDiskWriteFailure() && diskWriteAll(fd, pos, src, numBytes);
    endDirectWritePiece(activeSlot, seq, ok, /*ranPhysical=*/true);
    return ok;
}

bool DiskWriteBehindCore::consumeFailedWrite(int fd, ssize_t pos) noexcept
{
    if (!hasTrackedState())
    {
        return false;
    }
    auto handle = resolveFileHandle(fd);
    uint64_t const fileGen = handle != nullptr ? handle->fileGeneration : 0;
    std::shared_ptr<DiskWriteBehindInstance> const inst = handle != nullptr ? handle->instance : nullptr;
    if (inst != nullptr && inst->effectiveLimit.load(std::memory_order_acquire) == 0
        && inst->trackedSlots.load(std::memory_order_acquire) == 0
        && !mHasEmergencyFailure.load(std::memory_order_acquire))
    {
        return false;
    }
    DiskPageKey const key{fd, fileGen, pos};
    std::lock_guard<std::mutex> lock(mPageMutex);
    if (isEmergencyFailedLocked(key, handle.get()))
    {
        return true;
    }
    auto it = mPages.find(key);
    if (it == mPages.end())
    {
        return false;
    }
    auto& slot = it->second;
    if (slot->state == DiskPageState::kFailed && !slot->retainedFailureReported)
    {
        // Report once for retained-copy invalidation while keeping state == kFailed so normal reads remain rejected.
        slot->retainedFailureReported = true;
        return true;
    }
    return false;
}

void DiskWriteBehindCore::discardPages(int fd, ssize_t minPos, uint64_t fileGeneration) noexcept
{
    auto resolvedHandle = resolveFileHandle(fd);
    if (fileGeneration == 0 && resolvedHandle != nullptr)
    {
        fileGeneration = resolvedHandle->fileGeneration;
    }
    if (resolvedHandle != nullptr && resolvedHandle->fileGeneration != fileGeneration)
    {
        resolvedHandle.reset();
    }

    DiskPageKey const startKey{fd, fileGeneration, fileGeneration != 0 ? minPos : std::numeric_limits<ssize_t>::min()};
    constexpr size_t kReleaseBatchSize = 64;
    std::array<std::shared_ptr<StagedDiskPage>, kReleaseBatchSize> releaseBatch;
    size_t batchCount = 0;
    bool changed = false;

    auto releaseStagedBatch = [&]() noexcept
    {
        for (size_t i = 0; i < batchCount; ++i)
        {
            releaseBatch[i].reset();
        }
        batchCount = 0;
    };

    {
        // Always acquire mPageMutex (never skip via lockless hasTrackedState()) so full-file teardown
        // strictly serializes with concurrent recordUntrackedWriteFailure / prepareWriteSlotResolved.
        // Do NOT mark resolvedHandle->retired here: discardPages(fd, 0) is also called for live files
        // when clearing unused staging or shrinking a pool to zero before re-expanding; permanent file
        // retirement uses retireFile().
        std::unique_lock<std::mutex> lock(mPageMutex);
        bool sweptFromStart = true;
        DiskPageKey cursorKey = startKey;
        for (;;)
        {
            bool busy = false;
            bool hitBatchLimit = false;
            bool erasedAny = false;
            DiskPageKey resumeKey = startKey;

            auto it = mPages.lower_bound(cursorKey);
            while (it != mPages.end() && it->first.fd == fd
                && (fileGeneration == 0 || it->first.fileGeneration == fileGeneration))
            {
                if (it->first.pos < minPos)
                {
                    ++it;
                    continue;
                }
                auto& slot = it->second;
                slot->retiring.store(true, std::memory_order_release);
                if (slot->activePhysicalThreads > 0 || slot->activeReaders > 0 || slot->activeFailedUntrackedWriters > 0
                    || slot->pendingFlushQueueOps > 0)
                {
                    busy = true;
                    ++it;
                    continue;
                }
                if (slot->stagedPage != nullptr)
                {
                    if (batchCount == kReleaseBatchSize)
                    {
                        hitBatchLimit = true;
                        resumeKey = it->first;
                        break;
                    }
                    releaseBatch[batchCount++] = std::move(slot->stagedPage);
                }
                slot->stagedSeq = 0;
                slot->flushPermanentlyFailed = false;
                setSlotStateCounters(*slot, DiskPageState::kOnDisk, mStagedPages, mFailedPages);
                if (slot->ownerInstance != nullptr)
                {
                    slot->ownerInstance->trackedSlots.fetch_sub(1, std::memory_order_acq_rel);
                }
                slot->erased.store(true, std::memory_order_release);
                it = mPages.erase(it);
                erasedAny = true;
                changed = true;
            }
            if (erasedAny)
            {
                mTrackedPages.store(mPages.size(), std::memory_order_release);
                mStateEpoch.fetch_add(1, std::memory_order_acq_rel);
                mPageCv.notify_all();
            }
            if (hitBatchLimit)
            {
                lock.unlock();
                releaseStagedBatch();
                sweptFromStart = false;
                cursorKey = resumeKey;
                lock.lock();
                continue;
            }
            if (!sweptFromStart && !busy)
            {
                sweptFromStart = true;
                cursorKey = startKey;
                continue;
            }
            if (busy)
            {
                if (batchCount > 0)
                {
                    lock.unlock();
                    releaseStagedBatch();
                    lock.lock();
                }
                else
                {
                    mPageCv.wait(lock);
                }
                sweptFromStart = true;
                cursorKey = startKey;
                continue;
            }
            clearEmergencyFailuresForFileLocked(fd, fileGeneration, minPos, resolvedHandle.get());
            break;
        }
    }
    releaseStagedBatch();
    if (changed)
    {
        notifyStateChange();
    }
}

size_t DiskWriteBehindCore::stagedPageCount() const noexcept
{
    return mStagedPages.load(std::memory_order_acquire);
}

DiskWriteBehindStats DiskWriteBehindCore::stats(bool reset) noexcept
{
    DiskWriteBehindStats s{};
    {
        std::lock_guard<std::mutex> lock(mQuotaMutex);
        s.processCapacityBytes = mCapacity;
        s.logicalReservedBytes = mLogicalReservedTotal;
        s.activePositiveInstances = mActivePositiveInstances;
    }
    {
        std::lock_guard<std::mutex> lock(mBufferMutex);
        s.liveAllocatedBytes = mLiveAllocatedBytes;
        s.allocatingBytes = mAllocatingBytes;
        s.freeBytes = mFreeBytes;
        s.releasingBytes = mReleasingBytes;
        s.peakPhysicalBytes = mPeakPhysicalBytes;
        s.bufferAllocations = mBufferAllocations;
        s.bufferReuses = mBufferReuses;
        if (reset)
        {
            mPeakPhysicalBytes = physicalBytesLocked();
            mBufferAllocations = 0;
            mBufferReuses = 0;
        }
    }
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        s.stagedPages = mStagedPages.load(std::memory_order_relaxed);
        s.failedPages = mFailedPages.load(std::memory_order_relaxed);
        s.trackedPages = mPages.size();
        s.flushPermanentFailures = mFlushPermanentFailures;
        s.rejectedFailedReads = mRejectedFailedReads;
        if (reset)
        {
            mFlushPermanentFailures = 0;
            mRejectedFailedReads = 0;
        }
    }
    return s;
}

DiskWriteBehindHostBudgetSnapshot DiskWriteBehindCore::hostBudgetSnapshot() const noexcept
{
    DiskWriteBehindHostBudgetSnapshot snap{};
    {
        std::lock_guard<std::mutex> lock(mQuotaMutex);
        snap.processCapacityBytes = mCapacity;
        snap.activePositiveInstances = mActivePositiveInstances;
    }
    {
        std::lock_guard<std::mutex> lock(mBufferMutex);
        // Only liveAllocatedBytes + freeBytes are physically resident in RAM (already reflected in MemAvailable).
        // allocatingBytes (not yet allocated) and releasingBytes (about to be freed) must not be credited as resident.
        snap.residentBytes = mLiveAllocatedBytes + mFreeBytes;
        snap.releasingBytes = mReleasingBytes;
        snap.releaseBeginEpoch = mReleaseBeginEpoch;
    }
    return snap;
}

bool DiskWriteBehindCore::isUnrepairableEmergencySlot(
    int fd, uint64_t fileGen, ssize_t pos, DiskFileHandle const* handle) const noexcept
{
    if (!mHasEmergencyFailure.load(std::memory_order_acquire))
    {
        return false;
    }
    std::lock_guard<std::mutex> lock(mPageMutex);
    return isUnrepairableEmergencySlotLocked(DiskPageKey{fd, fileGen, pos}, handle);
}

void DiskWriteBehindCore::resetCountersForTesting() noexcept
{
    {
        std::lock_guard<std::mutex> lock(mBufferMutex);
        mPeakPhysicalBytes = physicalBytesLocked();
        mBufferAllocations = 0;
        mBufferReuses = 0;
    }
    {
        std::lock_guard<std::mutex> lock(mPageMutex);
        mFlushPermanentFailures = 0;
        mRejectedFailedReads = 0;
    }
}

void DiskWriteBehindCore::injectFailureRecordAllocFailuresForTesting(uint64_t count) noexcept
{
    mInjectedFailureRecordAllocFailures.store(count, std::memory_order_release);
}

bool DiskWriteBehindCore::consumeFailureRecordAllocFailureForTesting() noexcept
{
    uint64_t cur = mInjectedFailureRecordAllocFailures.load(std::memory_order_relaxed);
    while (cur > 0)
    {
        if (mInjectedFailureRecordAllocFailures.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel))
        {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// DiskIoTransfer
// ---------------------------------------------------------------------------

bool DiskIoTransfer::ensureWriteTaskStates(size_t numWriteTasks) noexcept
{
    if (numWriteTasks <= 1)
    {
        extraWriteTaskCount = 0;
        return true;
    }
    size_t const needExtra = numWriteTasks - 1;
    if (extraWriteTaskCount >= needExtra)
    {
        return true;
    }
    try
    {
        extraWriteTaskStates = std::make_unique<WriteTaskState[]>(needExtra);
        extraWriteTaskCount = needExtra;
        return true;
    }
    catch (...)
    {
        extraWriteTaskStates.reset();
        extraWriteTaskCount = 0;
        return false;
    }
}

void DiskIoTransfer::unlinkInFlightUntracked(bool notifyWaiters) noexcept
{
    inFlightUntrackedNodes.unlinkAll(notifyWaiters);
}

DiskIoTransfer::FileOpsAcquireStatus DiskIoTransfer::acquireFileOpsFromHandles(
    std::vector<std::pair<int, std::shared_ptr<DiskFileHandle>>> const& distinctHandles) noexcept
{
    if (fileOpsAcquired)
    {
        return FileOpsAcquireStatus::kOk;
    }
    try
    {
        fileOpLeases.reserve(distinctHandles.size());
    }
    catch (...)
    {
        return FileOpsAcquireStatus::kOutOfMemory;
    }
    for (auto const& [fd, handle] : distinctHandles)
    {
        (void) fd;
        if (handle == nullptr)
        {
            continue;
        }
        bool duplicate = false;
        for (auto const& existing : fileOpLeases)
        {
            if (existing.handle() == handle.get())
            {
                duplicate = true;
                break;
            }
        }
        if (duplicate)
        {
            continue;
        }
        auto lease = DiskFileOpLease::tryAcquire(handle);
        if (!lease)
        {
            fileOpLeases.clear();
            return FileOpsAcquireStatus::kRetired;
        }
        fileOpLeases.push_back(std::move(lease));
    }
    fileOpsAcquired = true;
    return FileOpsAcquireStatus::kOk;
}

DiskIoTransfer::FileOpsAcquireStatus DiskIoTransfer::acquireFileOpsDetailed() noexcept
{
    if (fileOpsAcquired)
    {
        return FileOpsAcquireStatus::kOk;
    }
    auto addUnique = [this](std::shared_ptr<DiskFileHandle> const& handle) noexcept -> FileOpsAcquireStatus
    {
        if (handle == nullptr)
        {
            return FileOpsAcquireStatus::kOk;
        }
        for (auto const& existing : fileOpLeases)
        {
            if (existing.handle() == handle.get())
            {
                return FileOpsAcquireStatus::kOk;
            }
        }
        auto lease = DiskFileOpLease::tryAcquire(handle);
        if (!lease)
        {
            return FileOpsAcquireStatus::kRetired;
        }
        try
        {
            fileOpLeases.push_back(std::move(lease));
        }
        catch (std::exception const&)
        {
            return FileOpsAcquireStatus::kOutOfMemory;
        }
        return FileOpsAcquireStatus::kOk;
    };

    FileOpsAcquireStatus status = FileOpsAcquireStatus::kOk;
    if (isRead)
    {
        for (auto const& r : reads)
        {
            status = addUnique(r.fileHandle);
            if (status != FileOpsAcquireStatus::kOk)
            {
                break;
            }
        }
    }
    else
    {
        for (auto const& w : writes)
        {
            auto const& handle
                = w.fileHandle != nullptr ? w.fileHandle : (w.slot != nullptr ? w.slot->fileHandle : w.fileHandle);
            status = addUnique(handle);
            if (status != FileOpsAcquireStatus::kOk)
            {
                break;
            }
        }
    }
    if (status != FileOpsAcquireStatus::kOk)
    {
        fileOpLeases.clear();
        return status;
    }
    fileOpsAcquired = true;
    return FileOpsAcquireStatus::kOk;
}

bool DiskIoTransfer::acquireFileOps() noexcept
{
    return acquireFileOpsDetailed() == FileOpsAcquireStatus::kOk;
}

void DiskIoTransfer::releaseFileOps() noexcept
{
    fileOpLeases.clear();
    fileOpsAcquired = false;
}

DiskIoTransfer::~DiskIoTransfer()
{
    unlinkInFlightUntracked(/*notifyWaiters=*/true);
    releaseFileOps();
    if (writeBehind != nullptr)
    {
        size_t const unconsumed = unconsumedStagingBytes.exchange(0, std::memory_order_acq_rel);
        if (unconsumed > 0)
        {
            writeBehind->unreserveStaging(stagedInstance, unconsumed);
        }
    }
    if (onDestroy)
    {
        onDestroy(*this);
    }
}

size_t DiskIoTransfer::numTasks() const noexcept
{
    return isRead ? reads.size() : writes.size();
}

void DiskIoTransfer::finish() noexcept
{
    // Release per-file operation leases once all worker pieces have finished touching caller buffers and fds,
    // before invoking onComplete or waking waiters so external holders of completed transfers never pin activeOps.
    releaseFileOps();
    if (!ok.load(std::memory_order_acquire))
    {
        TLLM_LOG_ERROR(isRead ? "[kvCacheManagerV2Utils] async disk-to-host copy failed.\n"
                              : "[kvCacheManagerV2Utils] async host-to-disk copy failed.\n");
    }
    if (onComplete)
    {
        onComplete(*this);
    }
    completed.store(true, std::memory_order_release);
    completed.notify_all();
}

void DiskIoTransfer::wait() const noexcept
{
    while (!completed.load(std::memory_order_acquire))
    {
        completed.wait(false, std::memory_order_acquire);
    }
}

// ---------------------------------------------------------------------------
// DiskIoPoolCore
// ---------------------------------------------------------------------------

DiskIoPoolCore::DiskIoPoolCore(ssize_t chunkBytes, DiskWriteBehindCore* writeBehind) noexcept
    : mChunkBytes(chunkBytes > 0 ? chunkBytes : kDefaultDiskIoChunkBytes)
    , mWriteBehind(writeBehind)
{
    if (mWriteBehind != nullptr)
    {
        mWriteBehind->setStateChangeCallback([this]() { onPageStateChanged(); });
        mWriteBehind->setUrgentReaderCallback([this](int fd, ssize_t pos) { promoteSlot(fd, pos); });
    }
}

DiskIoPoolCore::~DiskIoPoolCore()
{
    stop();
    if (mWriteBehind != nullptr)
    {
        mWriteBehind->setStateChangeCallback(nullptr);
        mWriteBehind->setUrgentReaderCallback(nullptr);
    }
}

void DiskIoPoolCore::setWriteBehind(DiskWriteBehindCore* writeBehind) noexcept
{
    mWriteBehind = writeBehind;
    if (mWriteBehind != nullptr)
    {
        mWriteBehind->setStateChangeCallback([this]() { onPageStateChanged(); });
        mWriteBehind->setUrgentReaderCallback([this](int fd, ssize_t pos) { promoteSlot(fd, pos); });
    }
}

size_t DiskIoPoolCore::normalizeMaxWriters(size_t maxWriters) noexcept
{
    return maxWriters == 0 ? kUnlimitedWriters : maxWriters;
}

size_t DiskIoPoolCore::reportMaxWriters(size_t maxWriters) noexcept
{
    return maxWriters == kUnlimitedWriters ? 0 : maxWriters;
}

size_t DiskIoPoolCore::start(size_t numThreads, size_t maxWriters, bool detach) noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    if (mThreads != 0)
    {
        return mThreads;
    }
    mDetached = detach;
    mStopping = false;
    mMaxWriters = normalizeMaxWriters(maxWriters);
    size_t started = 0;
    try
    {
        if (!detach)
        {
            mWorkers.reserve(numThreads);
        }
        for (; started < numThreads; ++started)
        {
            std::thread worker([this] { runWorker(); });
            if (detach)
            {
                worker.detach();
            }
            else
            {
                mWorkers.push_back(std::move(worker));
            }
        }
    }
    catch (std::exception const& e)
    {
        TLLM_LOG_WARNING(
            "[kvCacheManagerV2Utils] started %zu of %zu disk I/O threads: %s", started, numThreads, e.what());
    }
    mThreads = started;
    return started;
}

void DiskIoPoolCore::stop() noexcept
{
    std::vector<std::thread> workers;
    {
        std::unique_lock<std::mutex> lock(mMutex);
        if (mDetached || mWorkers.empty())
        {
            return;
        }
        mBackgroundDelay = std::chrono::steady_clock::duration{0};
        mFlushDelay = std::chrono::steady_clock::duration{0};
        mWriteHoldGeneration += 1;
        mWriteHoldDeadline = {};
        mWriteHoldActive.store(false, std::memory_order_release);
        mCv.notify_all();
        mWriteHoldCv.notify_all();
        mIdleCv.wait(lock, [this] { return mInFlight == 0; });
        mStopping = true;
        workers = std::move(mWorkers);
    }
    mCv.notify_all();
    mInlineWriterCv.notify_all();
    mWriteHoldCv.notify_all();
    for (auto& worker : workers)
    {
        if (worker.joinable())
        {
            worker.join();
        }
    }
}

void DiskIoPoolCore::delayBackground(std::chrono::steady_clock::duration delay) noexcept
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mBackgroundDelay = delay.count() > 0 ? delay : std::chrono::steady_clock::duration{0};
    }
    mCv.notify_all();
}

void DiskIoPoolCore::delayFlushes(std::chrono::steady_clock::duration delay) noexcept
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mFlushDelay = delay.count() > 0 ? delay : std::chrono::steady_clock::duration{0};
    }
    mCv.notify_all();
}

void DiskIoPoolCore::holdWrites(std::chrono::steady_clock::duration duration) noexcept
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        ++mWriteHoldGeneration;
        bool const active = duration.count() > 0;
        mWriteHoldDeadline
            = active ? std::chrono::steady_clock::now() + duration : std::chrono::steady_clock::time_point{};
        mWriteHoldActive.store(active, std::memory_order_release);
    }
    mWriteHoldCv.notify_all();
}

bool DiskIoPoolCore::waitForWriteHoldWaitersForTesting(
    size_t count, std::chrono::steady_clock::duration timeout) noexcept
{
    std::unique_lock<std::mutex> lock(mMutex);
    return mWriteHoldCv.wait_for(lock, timeout, [this, count] { return mStopping || mWriteHoldWaiters >= count; })
        && !mStopping;
}

void DiskIoPoolCore::setWriteHoldDeadlineForTesting(std::chrono::steady_clock::duration duration) noexcept
{
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (!mWriteHoldActive.load(std::memory_order_acquire))
        {
            return;
        }
        mWriteHoldDeadline = std::chrono::steady_clock::now() + duration;
    }
    mWriteHoldCv.notify_all();
}

size_t DiskIoPoolCore::setMaxWriters(size_t maxWriters) noexcept
{
    size_t previous = 0;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        previous = reportMaxWriters(mMaxWriters);
        mMaxWriters = normalizeMaxWriters(maxWriters);
    }
    mCv.notify_all();
    mInlineWriterCv.notify_all();
    return previous;
}

DiskIoWriteCapStats DiskIoPoolCore::writeCapStats(bool reset) noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    DiskIoWriteCapStats const stats{
        mThreads,
        reportMaxWriters(mMaxWriters),
        mPeakWriters,
        mReadsPastCappedWrites,
        mExpiredWriteHolds,
    };
    if (reset)
    {
        mPeakWriters = mWritersRunning;
        mReadsPastCappedWrites = 0;
        mExpiredWriteHolds = 0;
    }
    return stats;
}

void DiskIoPoolCore::waitIdle() noexcept
{
    std::unique_lock<std::mutex> lock(mMutex);
    mIdleCv.wait(lock, [this] { return mInFlight == 0; });
}

void DiskIoPoolCore::waitFileIdle(std::shared_ptr<DiskFileHandle> const& handle) noexcept
{
    if (handle == nullptr)
    {
        waitIdle();
        return;
    }
    purgeRetiredFlushes();
    handle->waitOpsIdle();
}

void DiskIoPoolCore::injectQueuePushFailuresForTesting(uint64_t count, uint64_t skip) noexcept
{
    mInjectedQueuePushSkips.store(skip, std::memory_order_relaxed);
    mInjectedQueuePushFailures.store(count, std::memory_order_relaxed);
}

void DiskIoPoolCore::setFlushRetryPolicyForTesting(
    uint32_t maxAttempts, std::chrono::steady_clock::duration retryDelay) noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    mMaxFlushAttempts = std::max<uint32_t>(1, maxAttempts);
    mFlushRetryDelay = retryDelay.count() >= 0 ? retryDelay : std::chrono::steady_clock::duration{0};
}

void DiskIoPoolCore::maybeInjectQueueFailure()
{
    uint64_t skip = mInjectedQueuePushSkips.load(std::memory_order_relaxed);
    while (skip > 0)
    {
        if (mInjectedQueuePushSkips.compare_exchange_weak(skip, skip - 1, std::memory_order_relaxed))
        {
            return;
        }
    }
    uint64_t inject = mInjectedQueuePushFailures.load(std::memory_order_relaxed);
    while (inject > 0)
    {
        if (mInjectedQueuePushFailures.compare_exchange_weak(inject, inject - 1, std::memory_order_relaxed))
        {
            throw std::bad_alloc();
        }
    }
}

void DiskIoPoolCore::onPageStateChanged() noexcept
{
    bool woke = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (!mBlockedReads.empty())
        {
            mReads.splice(mReads.begin(), mBlockedReads);
            woke = true;
        }
        if (!mBlockedWrites.empty())
        {
            mWrites.splice(mWrites.begin(), mBlockedWrites);
            woke = true;
        }
        if (!mBlockedFlushes.empty())
        {
            mFlush.splice(mFlush.begin(), mBlockedFlushes);
            woke = true;
        }
        if (!mBlockedBackground.empty())
        {
            mBackground.splice(mBackground.begin(), mBlockedBackground);
            woke = true;
        }
    }
    if (woke)
    {
        mCv.notify_all();
    }
}

void DiskIoPoolCore::submit(std::shared_ptr<DiskIoTransfer> const& transfer) noexcept
{
    size_t const tasks = transfer->numTasks();
    if (tasks == 0 || transfer->numBytes <= 0)
    {
        transfer->remaining.store(0, std::memory_order_release);
        transfer->finish();
        return;
    }

    if (!transfer->acquireFileOps())
    {
        if (!transfer->isRead && mWriteBehind != nullptr)
        {
            size_t const unconsumed = transfer->unconsumedStagingBytes.exchange(0, std::memory_order_acq_rel);
            if (unconsumed > 0)
            {
                mWriteBehind->unreserveStaging(transfer->stagedInstance, unconsumed);
            }
            for (auto const& w : transfer->writes)
            {
                if (w.slot != nullptr)
                {
                    mWriteBehind->cancelPreparedWrite(
                        w.slot, /*markFailed=*/false, transfer->submitOrder, transfer->numBytes);
                }
            }
        }
        transfer->unlinkInFlightUntracked(/*notifyWaiters=*/true);
        transfer->ok.store(false, std::memory_order_release);
        transfer->remaining.store(0, std::memory_order_release);
        transfer->finish();
        return;
    }

    if (!transfer->isRead && mWriteBehind != nullptr && tasks > 1)
    {
        bool needsWriteTaskStates = false;
        for (size_t task = 0; task < tasks; ++task)
        {
            if (transfer->writes[task].slot == nullptr && transfer->tryWriteTaskState(task) == nullptr)
            {
                needsWriteTaskStates = true;
                break;
            }
        }
        if (needsWriteTaskStates && !transfer->ensureWriteTaskStates(tasks))
        {
            if (transfer->submitOrder == 0)
            {
                transfer->submitOrder = mWriteBehind->nextOrderSeq();
            }
            size_t const unconsumed = transfer->unconsumedStagingBytes.exchange(0, std::memory_order_acq_rel);
            if (unconsumed > 0)
            {
                mWriteBehind->unreserveStaging(transfer->stagedInstance, unconsumed);
            }
            for (auto const& w : transfer->writes)
            {
                if (w.slot != nullptr)
                {
                    mWriteBehind->cancelPreparedWrite(w.slot, /*markFailed=*/true, w.writeSeq, transfer->numBytes);
                }
                else
                {
                    mWriteBehind->recordUntrackedWriteFailure(w.fd, w.fileGeneration, w.pos, transfer->submitOrder,
                        /*pinOut=*/nullptr, /*isRepeatPiece=*/false, transfer->numBytes, w.fileHandle);
                }
            }
            transfer->unlinkInFlightUntracked(/*notifyWaiters=*/true);
            transfer->ok.store(false, std::memory_order_release);
            transfer->remaining.store(0, std::memory_order_release);
            transfer->finish();
            return;
        }
    }

    auto const selectWriteQueueKind = [&](size_t startTask) noexcept -> QueueKind
    {
        if (!transfer->isBackground || transfer->promoted)
        {
            return QueueKind::kWrite;
        }
        for (size_t task = startTask; task < tasks; ++task)
        {
            auto const& w = transfer->writes[task];
            if (w.slot != nullptr && w.slot->urgentReaders.load(std::memory_order_acquire) > 0)
            {
                return QueueKind::kWrite;
            }
        }
        return QueueKind::kBackground;
    };

    size_t const stagedTasks
        = (!transfer->isRead && mWriteBehind != nullptr) ? std::min(transfer->stagedTaskCount, tasks) : 0;
    if (stagedTasks > 0)
    {
        size_t const directTasks = tasks - stagedTasks;
        ssize_t const chunk = mChunkBytes;
        size_t const piecesPerDirectTask
            = directTasks > 0 ? static_cast<size_t>((transfer->numBytes + chunk - 1) / chunk) : 0;
        size_t const numPieces = stagedTasks + directTasks * piecesPerDirectTask;

        for (size_t task = stagedTasks; task < tasks; ++task)
        {
            if (transfer->writes[task].slot == nullptr)
            {
                auto* ts = transfer->tryWriteTaskState(task);
                assert(ts != nullptr);
                if (ts != nullptr)
                {
                    ts->reset(piecesPerDirectTask);
                }
            }
        }
        transfer->completed.store(false, std::memory_order_relaxed);
        transfer->remaining.store(numPieces, std::memory_order_release);

        for (size_t task = 0; task < stagedTasks; ++task)
        {
            auto& w = transfer->writes[task];
            assert(w.slot != nullptr);
            if (mWriteBehind->isUnrepairableEmergencySlot(w.fd, w.fileGeneration, w.pos, w.fileHandle.get()))
            {
                transfer->ok.store(false, std::memory_order_release);
                mWriteBehind->cancelPreparedWrite(w.slot, /*markFailed=*/false, w.writeSeq, transfer->numBytes);
                w.writeSeq = 0;
                continue;
            }
            w.writeSeq = mWriteBehind->activateStagedWrite(w.slot, w.writeSeq);
        }
        if (directTasks > 0)
        {
            if (transfer->submitOrder == 0)
            {
                transfer->submitOrder = mWriteBehind->nextOrderSeq();
            }
            for (size_t task = stagedTasks; task < tasks; ++task)
            {
                auto& w = transfer->writes[task];
                if (w.slot != nullptr)
                {
                    w.writeSeq = mWriteBehind->activateDirectWrite(
                        w.slot, piecesPerDirectTask, w.writeSeq, transfer->numBytes);
                }
            }
        }

        size_t queuedPieces = 0;
        size_t failedStageTask = stagedTasks;
        size_t failedDirectTask = tasks;
        ssize_t failedDirectOffset = 0;
        bool enqueueFailed = false;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mInFlight += numPieces;
            auto const queued = std::chrono::steady_clock::now();
            for (size_t task = 0; task < stagedTasks; ++task)
            {
                try
                {
                    maybeInjectQueueFailure();
                    Piece p;
                    p.kind = QueueKind::kStage;
                    p.transfer = transfer;
                    p.task = task;
                    p.offset = 0;
                    p.length = transfer->numBytes;
                    p.queued = queued;
                    mStage.push_back(std::move(p));
                    ++queuedPieces;
                }
                catch (std::exception const&)
                {
                    failedStageTask = task;
                    failedDirectTask = stagedTasks;
                    failedDirectOffset = 0;
                    enqueueFailed = true;
                    break;
                }
            }
            if (!enqueueFailed && directTasks > 0)
            {
                QueueKind const directKind = selectWriteQueueKind(stagedTasks);
                auto& queue = queueForKindLocked(directKind);
                for (size_t task = stagedTasks; task < tasks && !enqueueFailed; ++task)
                {
                    for (ssize_t offset = 0; offset < transfer->numBytes; offset += chunk)
                    {
                        try
                        {
                            maybeInjectQueueFailure();
                            Piece p;
                            p.kind = directKind;
                            p.transfer = transfer;
                            p.task = task;
                            p.offset = offset;
                            p.length = std::min(chunk, transfer->numBytes - offset);
                            p.queued = queued;
                            queue.push_back(std::move(p));
                            ++queuedPieces;
                        }
                        catch (std::exception const&)
                        {
                            failedDirectTask = task;
                            failedDirectOffset = offset;
                            enqueueFailed = true;
                            break;
                        }
                    }
                }
            }
        }
        if (queuedPieces > 0)
        {
            mCv.notify_all();
        }
        if (!enqueueFailed)
        {
            return;
        }
        for (size_t task = failedStageTask; task < stagedTasks; ++task)
        {
            runStageTaskInline(transfer, task);
        }
        for (size_t task = failedDirectTask; task < tasks; ++task)
        {
            ssize_t const startOffset = (task == failedDirectTask) ? failedDirectOffset : 0;
            for (ssize_t offset = startOffset; offset < transfer->numBytes; offset += chunk)
            {
                runDirectWriteInline(transfer, task, offset, std::min(chunk, transfer->numBytes - offset));
            }
        }
        return;
    }

    ssize_t const chunk = mChunkBytes;
    size_t const piecesPerTask = static_cast<size_t>((transfer->numBytes + chunk - 1) / chunk);
    size_t const numPieces = tasks * piecesPerTask;
    transfer->completed.store(false, std::memory_order_relaxed);
    transfer->remaining.store(numPieces, std::memory_order_release);

    if (transfer->isRead)
    {
        for (auto& r : transfer->reads)
        {
            if (r.pin != nullptr)
            {
                r.pin->singlePiece = (piecesPerTask == 1);
                r.pin->remainingPieces = piecesPerTask;
            }
        }
    }
    else if (mWriteBehind != nullptr)
    {
        for (size_t task = 0; task < tasks; ++task)
        {
            if (transfer->writes[task].slot == nullptr)
            {
                auto* ts = transfer->tryWriteTaskState(task);
                assert(ts != nullptr);
                if (ts != nullptr)
                {
                    ts->reset(piecesPerTask);
                }
            }
        }
        if (transfer->submitOrder == 0)
        {
            transfer->submitOrder = mWriteBehind->nextOrderSeq();
        }
        for (auto& w : transfer->writes)
        {
            if (w.slot != nullptr)
            {
                w.writeSeq = mWriteBehind->activateDirectWrite(w.slot, piecesPerTask, w.writeSeq, transfer->numBytes);
            }
        }
    }

    size_t queuedPieces = 0;
    size_t nextTask = 0;
    ssize_t nextOffset = 0;
    bool enqueueFailed = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mInFlight += numPieces;
        QueueKind const kind = transfer->isRead ? QueueKind::kRead : selectWriteQueueKind(0);
        auto& queue = queueForKindLocked(kind);
        auto const queued = std::chrono::steady_clock::now();
        for (size_t task = 0; task < tasks && !enqueueFailed; ++task)
        {
            for (ssize_t offset = 0; offset < transfer->numBytes; offset += chunk)
            {
                try
                {
                    maybeInjectQueueFailure();
                    Piece p;
                    p.kind = kind;
                    p.transfer = transfer;
                    p.task = task;
                    p.offset = offset;
                    p.length = std::min(chunk, transfer->numBytes - offset);
                    p.queued = queued;
                    queue.push_back(std::move(p));
                    ++queuedPieces;
                }
                catch (std::exception const&)
                {
                    nextTask = task;
                    nextOffset = offset;
                    enqueueFailed = true;
                    break;
                }
            }
        }
    }

    if (queuedPieces > 0)
    {
        mCv.notify_all();
    }

    if (!enqueueFailed)
    {
        return;
    }

    for (size_t task = nextTask; task < tasks; ++task)
    {
        ssize_t const startOffset = (task == nextTask) ? nextOffset : 0;
        for (ssize_t offset = startOffset; offset < transfer->numBytes; offset += chunk)
        {
            ssize_t const length = std::min(chunk, transfer->numBytes - offset);
            if (transfer->isRead)
            {
                runReadInline(transfer, task, offset, length);
            }
            else
            {
                runDirectWriteInline(transfer, task, offset, length);
            }
        }
    }
}

void DiskIoPoolCore::promote(std::shared_ptr<DiskIoTransfer> const& transfer) noexcept
{
    bool moved = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (transfer->promoted)
        {
            return;
        }
        transfer->promoted = true;
        auto promoteFrom = [&](std::list<Piece>& src, std::list<Piece>& dst)
        {
            for (auto it = src.begin(); it != src.end();)
            {
                if (it->transfer != transfer)
                {
                    ++it;
                    continue;
                }
                auto current = it++;
                current->kind = QueueKind::kWrite;
                dst.splice(dst.end(), src, current);
                moved = true;
            }
        };
        promoteFrom(mBackground, mWrites);
        promoteFrom(mBlockedBackground, mBlockedWrites);
    }
    if (moved)
    {
        mCv.notify_all();
    }
}

void DiskIoPoolCore::promoteSlot(int fd, ssize_t pos) noexcept
{
    bool moved = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        auto promoteFrom = [&](std::list<Piece>& src, std::list<Piece>& dst)
        {
            for (auto it = src.begin(); it != src.end();)
            {
                auto const& w = it->transfer->writes[it->task];
                if (w.fd != fd || w.pos != pos)
                {
                    ++it;
                    continue;
                }
                auto current = it++;
                current->kind = QueueKind::kWrite;
                dst.splice(dst.end(), src, current);
                moved = true;
            }
        };
        promoteFrom(mBackground, mWrites);
        promoteFrom(mBlockedBackground, mBlockedWrites);
    }
    if (moved)
    {
        mCv.notify_all();
    }
}

void DiskIoPoolCore::purgeRetiredFlushes() noexcept
{
    std::list<Piece> discarded;
    size_t removed = 0;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        auto prune = [&](std::list<Piece>& queue)
        {
            for (auto it = queue.begin(); it != queue.end();)
            {
                if (isFlushSlotRetired(it->flushSlot.get()))
                {
                    auto cur = it++;
                    discarded.splice(discarded.end(), queue, cur);
                    ++removed;
                }
                else
                {
                    ++it;
                }
            }
        };
        prune(mFlush);
        prune(mBlockedFlushes);
    }
    if (removed == 0)
    {
        return;
    }
    // Release StagedDiskPage buffers outside mMutex before decrementing mInFlight so waitIdle() never
    // observes an idle pool while retired staging buffers are still releasing physical/logical quota.
    discarded.clear();
    bool notifyIdle = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        assert(mInFlight >= removed);
        mInFlight -= removed;
        notifyIdle = mInFlight == 0;
    }
    if (notifyIdle)
    {
        mIdleCv.notify_all();
    }
}

bool DiskIoPoolCore::canStartWriteLocked() const noexcept
{
    return mWritersRunning < mMaxWriters;
}

bool DiskIoPoolCore::backgroundReadyLocked(std::chrono::steady_clock::time_point now) const noexcept
{
    return !mBackground.empty() && now - mBackground.front().queued >= mBackgroundDelay;
}

std::list<DiskIoPoolCore::Piece>::const_iterator DiskIoPoolCore::firstReadyFlushLocked(
    std::chrono::steady_clock::time_point now) const noexcept
{
    for (auto it = mFlush.cbegin(); it != mFlush.cend(); ++it)
    {
        auto const delay = std::max(mFlushDelay, it->minDelay);
        if (now - it->queued >= delay)
        {
            return it;
        }
    }
    return mFlush.cend();
}

std::chrono::steady_clock::time_point DiskIoPoolCore::earliestFlushReadyAtLocked() const noexcept
{
    auto earliest = std::chrono::steady_clock::time_point::max();
    for (auto const& piece : mFlush)
    {
        auto const readyAt = piece.queued + std::max(mFlushDelay, piece.minDelay);
        if (readyAt < earliest)
        {
            earliest = readyAt;
        }
    }
    return earliest;
}

bool DiskIoPoolCore::flushReadyLocked(std::chrono::steady_clock::time_point now) const noexcept
{
    return firstReadyFlushLocked(now) != mFlush.end();
}

bool DiskIoPoolCore::hasWriteReadyLocked(std::chrono::steady_clock::time_point now) const noexcept
{
    return !mWrites.empty() || flushReadyLocked(now) || backgroundReadyLocked(now);
}

bool DiskIoPoolCore::hasWorkLocked(std::chrono::steady_clock::time_point now) const noexcept
{
    return !mStage.empty() || !mReads.empty() || (canStartWriteLocked() && hasWriteReadyLocked(now));
}

std::list<DiskIoPoolCore::Piece>& DiskIoPoolCore::queueForKindLocked(QueueKind kind) noexcept
{
    switch (kind)
    {
    case QueueKind::kStage: return mStage;
    case QueueKind::kRead: return mReads;
    case QueueKind::kWrite: return mWrites;
    case QueueKind::kFlush: return mFlush;
    case QueueKind::kBackground: return mBackground;
    }
    return mReads;
}

std::list<DiskIoPoolCore::Piece>& DiskIoPoolCore::blockedQueueForKindLocked(QueueKind kind) noexcept
{
    switch (kind)
    {
    case QueueKind::kRead: return mBlockedReads;
    case QueueKind::kWrite: return mBlockedWrites;
    case QueueKind::kFlush: return mBlockedFlushes;
    case QueueKind::kBackground: return mBlockedBackground;
    case QueueKind::kStage: break;
    }
    return mBlockedReads;
}

void DiskIoPoolCore::popNextPieceLocked(
    std::chrono::steady_clock::time_point now, std::list<Piece>& dst, bool& isWrite) noexcept
{
    if (!mStage.empty())
    {
        isWrite = false;
        dst.splice(dst.end(), mStage, mStage.begin());
        return;
    }

    bool const readsWaiting = !mReads.empty();
    bool const writeAllowed = canStartWriteLocked();
    auto const readyFlush = writeAllowed ? firstReadyFlushLocked(now) : mFlush.end();
    bool const flushReady = readyFlush != mFlush.end();

    if (writeAllowed && (!readsWaiting || !mServedAgedPiece))
    {
        bool const writeOverdue = !mWrites.empty() && now - mWrites.front().queued >= kRequiredWriteMaxWait;
        bool const flushOverdue = flushReady && now - readyFlush->queued >= kRequiredWriteMaxWait;
        bool const bgOverdue
            = backgroundReadyLocked(now) && now - mBackground.front().queued >= kBackgroundWriteMaxWait;
        if (writeOverdue)
        {
            mServedAgedPiece = readsWaiting;
            isWrite = true;
            if (!flushOverdue || mWrites.front().queued <= readyFlush->queued)
            {
                dst.splice(dst.end(), mWrites, mWrites.begin());
            }
            else
            {
                dst.splice(dst.end(), mFlush, readyFlush);
            }
            return;
        }
        if (bgOverdue && (!flushReady || now - readyFlush->queued < kBackgroundWriteMaxWait))
        {
            mServedAgedPiece = readsWaiting;
            isWrite = true;
            dst.splice(dst.end(), mBackground, mBackground.begin());
            return;
        }
        if (flushOverdue)
        {
            mServedAgedPiece = readsWaiting;
            isWrite = true;
            dst.splice(dst.end(), mFlush, readyFlush);
            return;
        }
    }
    mServedAgedPiece = false;
    if (readsWaiting)
    {
        if (!writeAllowed && hasWriteReadyLocked(now))
        {
            ++mReadsPastCappedWrites;
        }
        isWrite = false;
        dst.splice(dst.end(), mReads, mReads.begin());
        return;
    }
    isWrite = true;
    if (!mWrites.empty() || flushReady)
    {
        if (!mWrites.empty() && (!flushReady || mWrites.front().queued <= readyFlush->queued))
        {
            dst.splice(dst.end(), mWrites, mWrites.begin());
        }
        else
        {
            dst.splice(dst.end(), mFlush, readyFlush);
        }
        return;
    }
    dst.splice(dst.end(), mBackground, mBackground.begin());
}

void DiskIoPoolCore::waitWriteHold() noexcept
{
    if (!mWriteHoldActive.load(std::memory_order_acquire))
    {
        return;
    }
    std::unique_lock<std::mutex> lock(mMutex);
    auto const now = std::chrono::steady_clock::now();
    if (mWriteHoldDeadline <= now)
    {
        mWriteHoldActive.store(false, std::memory_order_release);
        return;
    }
    uint64_t const generation = mWriteHoldGeneration;
    ++mWriteHoldWaiters;
    mWriteHoldCv.notify_all();
    while (!mStopping && mWriteHoldGeneration == generation)
    {
        auto const deadline = mWriteHoldDeadline;
        if (std::chrono::steady_clock::now() >= deadline)
        {
            ++mExpiredWriteHolds;
            mWriteHoldActive.store(false, std::memory_order_release);
            break;
        }
        mWriteHoldCv.wait_until(lock, deadline);
    }
    --mWriteHoldWaiters;
}

void DiskIoPoolCore::acquireInlineWriter() noexcept
{
    std::unique_lock<std::mutex> lock(mMutex);
    ++mInlineWriterWaiters;
    mInlineWriterCv.wait(lock, [this] { return mWritersRunning < mMaxWriters; });
    --mInlineWriterWaiters;
    ++mWritersRunning;
    mPeakWriters = std::max(mPeakWriters, mWritersRunning);
}

void DiskIoPoolCore::releaseInlineWriter() noexcept
{
    bool wakeInline = false;
    bool wakeWorker = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        --mWritersRunning;
        if (mWritersRunning < mMaxWriters)
        {
            wakeInline = mInlineWriterWaiters > 0;
            wakeWorker = !mWrites.empty() || !mFlush.empty() || !mBackground.empty();
        }
    }
    if (wakeInline)
    {
        mInlineWriterCv.notify_one();
    }
    if (wakeWorker)
    {
        mCv.notify_one();
    }
}

void DiskIoPoolCore::parkBlockedPiece(std::list<Piece>& node, bool isWrite, uint64_t observedEpoch) noexcept
{
    QueueKind const kind = node.front().kind;
    std::shared_ptr<DiskPageSlotState> flushSlot = kind == QueueKind::kFlush ? node.front().flushSlot : nullptr;
    bool wakeInline = false;
    bool wakeWorker = false;
    bool droppedRetiredFlush = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (isWrite)
        {
            --mWritersRunning;
            if (mWritersRunning < mMaxWriters)
            {
                wakeInline = mInlineWriterWaiters > 0;
                wakeWorker = !mWrites.empty() || !mFlush.empty() || !mBackground.empty();
            }
        }
        if (kind == QueueKind::kFlush && isFlushSlotRetired(flushSlot.get()))
        {
            droppedRetiredFlush = true;
        }
        else if (mWriteBehind != nullptr && mWriteBehind->stateEpoch() != observedEpoch)
        {
            auto& ready = queueForKindLocked(kind);
            ready.splice(ready.begin(), node);
            wakeWorker = true;
        }
        else
        {
            auto& blocked = blockedQueueForKindLocked(kind);
            blocked.splice(blocked.end(), node);
        }
    }
    if (droppedRetiredFlush)
    {
        // Release StagedDiskPage outside mMutex before releasing pendingFlushQueueOps or mInFlight.
        node.clear();
        if (mWriteBehind != nullptr)
        {
            mWriteBehind->releasePendingFlushQueueOp(flushSlot);
        }
        finishFlushPiece(/*isWrite=*/false);
    }
    else if (kind == QueueKind::kFlush && mWriteBehind != nullptr)
    {
        mWriteBehind->releasePendingFlushQueueOp(flushSlot);
    }
    if (wakeInline)
    {
        mInlineWriterCv.notify_one();
    }
    if (wakeWorker)
    {
        mCv.notify_all();
    }
}

void DiskIoPoolCore::requeueFlushPiece(std::list<Piece>& node, std::chrono::steady_clock::duration delay) noexcept
{
    std::shared_ptr<DiskPageSlotState> flushSlot = node.front().flushSlot;
    bool wakeInline = false;
    bool wakeWorker = false;
    bool droppedRetiredFlush = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        --mWritersRunning;
        if (isFlushSlotRetired(flushSlot.get()))
        {
            droppedRetiredFlush = true;
            if (mWritersRunning < mMaxWriters)
            {
                wakeInline = mInlineWriterWaiters > 0;
                wakeWorker = !mWrites.empty() || !mFlush.empty() || !mBackground.empty();
            }
        }
        else
        {
            auto& piece = node.front();
            piece.queued = std::chrono::steady_clock::now();
            piece.minDelay = delay.count() > 0 ? delay : std::chrono::steady_clock::duration{0};
            mFlush.splice(mFlush.end(), node);
            if (mWritersRunning < mMaxWriters)
            {
                wakeInline = mInlineWriterWaiters > 0;
                wakeWorker = true;
            }
        }
    }
    if (droppedRetiredFlush)
    {
        // Release StagedDiskPage outside mMutex before releasing pendingFlushQueueOps or mInFlight.
        node.clear();
        if (mWriteBehind != nullptr)
        {
            mWriteBehind->releasePendingFlushQueueOp(flushSlot);
        }
        finishFlushPiece(/*isWrite=*/false);
    }
    else if (mWriteBehind != nullptr)
    {
        mWriteBehind->releasePendingFlushQueueOp(flushSlot);
    }
    if (wakeInline)
    {
        mInlineWriterCv.notify_one();
    }
    if (wakeWorker)
    {
        mCv.notify_all();
    }
}

void DiskIoPoolCore::requeueDirectFallbackPiece(std::list<Piece>& node) noexcept
{
    bool wakeInline = false;
    bool wakeWorker = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        --mWritersRunning;
        auto& piece = node.front();
        piece.queued = std::chrono::steady_clock::now();
        piece.minDelay = std::chrono::steady_clock::duration{0};
        mWrites.splice(mWrites.end(), node);
        if (mWritersRunning < mMaxWriters)
        {
            wakeInline = mInlineWriterWaiters > 0;
            wakeWorker = true;
        }
    }
    if (wakeInline)
    {
        mInlineWriterCv.notify_one();
    }
    if (wakeWorker)
    {
        mCv.notify_all();
    }
}

void DiskIoPoolCore::finishPiece(
    std::shared_ptr<DiskIoTransfer>& transfer, size_t task, bool isWrite, bool releaseTransfer) noexcept
{
    if (mWriteBehind != nullptr && !transfer->isRead && task < transfer->writes.size()
        && transfer->writes[task].slot == nullptr)
    {
        if (auto* ts = transfer->tryWriteTaskState(task); ts != nullptr)
        {
            if (ts->remainingPieces.fetch_sub(1, std::memory_order_acq_rel) == 1)
            {
                auto& w = transfer->writes[task];
                if (w.failurePin.slot != nullptr || w.failurePin.emergency)
                {
                    mWriteBehind->endUntrackedWriteFailure(w.fd, w.fileGeneration, w.pos, w.failurePin);
                }
                if (!ts->failedOrSkipped.load(std::memory_order_acquire) && transfer->submitOrder != 0
                    && mWriteBehind->hasFailureState())
                {
                    bool const healthyManagedFile = (w.fileHandle != nullptr && !w.fileHandle->hasFailureState());
                    if (!healthyManagedFile)
                    {
                        uint64_t const startOrder = ts->startedBeforeFailure.load(std::memory_order_acquire)
                            ? 0
                            : ts->earliestStartOrder.load(std::memory_order_acquire);
                        mWriteBehind->clearUntrackedWriteFailure(w.fd, w.fileGeneration, w.pos, transfer->submitOrder,
                            startOrder, transfer->numBytes, w.fileHandle);
                    }
                }
            }
        }
    }
    if (transfer->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
    {
        if (mWriteBehind != nullptr && !transfer->isRead)
        {
            transfer->unlinkInFlightUntracked(/*notifyWaiters=*/true);
        }
        transfer->finish();
    }
    if (releaseTransfer)
    {
        transfer.reset();
    }
    finishFlushPiece(isWrite);
}

void DiskIoPoolCore::finishFlushPiece(bool isWrite) noexcept
{
    bool notifyIdle = false;
    bool wakeInline = false;
    bool wakeWorker = false;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (isWrite)
        {
            --mWritersRunning;
            if (mWritersRunning < mMaxWriters)
            {
                wakeInline = mInlineWriterWaiters > 0;
                wakeWorker = !mWrites.empty() || !mFlush.empty() || !mBackground.empty();
            }
        }
        if (--mInFlight == 0)
        {
            notifyIdle = true;
        }
    }
    if (wakeInline)
    {
        mInlineWriterCv.notify_one();
    }
    if (wakeWorker)
    {
        mCv.notify_one();
    }
    if (notifyIdle)
    {
        mIdleCv.notify_all();
    }
}

void DiskIoPoolCore::runFlushInline(
    std::shared_ptr<DiskPageSlotState> const& slot, uint64_t seq, std::shared_ptr<StagedDiskPage> const& page) noexcept
{
    uint32_t maxAttempts = kDefaultMaxFlushAttempts;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        maxAttempts = mMaxFlushAttempts;
    }
    for (uint32_t attempt = 1; attempt <= maxAttempts; ++attempt)
    {
        for (;;)
        {
            mWriteBehind->waitSlotWritable(slot, seq);
            acquireInlineWriter();
            uint64_t observedEpoch = 0;
            DiskPageOpStatus const status = mWriteBehind->tryBeginFlush(slot, seq, page.get(), observedEpoch);
            if (status == DiskPageOpStatus::kSuperseded)
            {
                releaseInlineWriter();
                return;
            }
            if (status == DiskPageOpStatus::kStart)
            {
                break;
            }
            releaseInlineWriter();
        }
        waitWriteHold();
        mWriteBehind->invokePhysicalWriteHook(slot->key.fd, slot->key.pos, seq, /*isFlush=*/true);
        bool const retired = slot->retiring.load(std::memory_order_acquire)
            || slot->erased.load(std::memory_order_acquire)
            || (slot->fileHandle != nullptr && slot->fileHandle->retired.load(std::memory_order_acquire));
        if (retired)
        {
            releaseInlineWriter();
            mWriteBehind->endFlush(slot, seq, page.get(), /*written=*/false, /*permanentFailure=*/false);
            return;
        }
        bool const ok = !takeInjectedDiskWriteFailure()
            && diskWriteAll(slot->key.fd, slot->key.pos, page->data(), static_cast<ssize_t>(page->size()));
        releaseInlineWriter();
        bool const finalAttempt = (attempt == maxAttempts);
        mWriteBehind->endFlush(slot, seq, page.get(), ok, /*permanentFailure=*/!ok && finalAttempt);
        if (ok || finalAttempt)
        {
            if (!ok)
            {
                TLLM_LOG_ERROR(
                    "[kvCacheManagerV2Utils] inline write-behind flush failed after %u attempt(s); keeping staged "
                    "copy readable\n",
                    attempt);
            }
            return;
        }
    }
}

void DiskIoPoolCore::runStageTaskWorker(std::list<Piece>& node) noexcept
{
    auto transfer = node.front().transfer;
    size_t const task = node.front().task;
    auto const& w = transfer->writes[task];
    size_t const bytes = static_cast<size_t>(transfer->numBytes);
    if (w.writeSeq == 0)
    {
        transfer->unconsumedStagingBytes.fetch_sub(bytes, std::memory_order_acq_rel);
        mWriteBehind->unreserveStaging(transfer->stagedInstance, bytes);
        node.clear();
        finishPiece(transfer, task, /*isWrite=*/false, /*releaseTransfer=*/true);
        return;
    }
    std::unique_ptr<std::byte[]> buf;
    try
    {
        buf = mWriteBehind->takeBuffer(bytes);
    }
    catch (std::exception const&)
    {
        buf.reset();
    }

    if (buf != nullptr)
    {
        std::shared_ptr<StagedDiskPage> page;
        try
        {
            // Transfer logical ownership from transfer to StagedDiskPage only once StagedDiskPage is constructed.
            page = std::make_shared<StagedDiskPage>(*mWriteBehind, transfer->stagedInstance, std::move(buf), bytes);
        }
        catch (std::exception const&)
        {
            if (buf != nullptr)
            {
                mWriteBehind->returnPhysicalBuffer(std::move(buf), bytes);
            }
            page.reset();
        }
        if (page != nullptr)
        {
            transfer->unconsumedStagingBytes.fetch_sub(bytes, std::memory_order_acq_rel);
            std::memcpy(page->data(), w.src, bytes);
            bool const published
                = mWriteBehind->publishStagedPage(w.slot, w.writeSeq, page, /*reserveFlushQueueOp=*/true);
            if (published)
            {
                auto flushSlot = w.slot;
                auto flushFileHandle = flushSlot->fileHandle != nullptr ? flushSlot->fileHandle : w.fileHandle;
                DiskFileOpLease flushLease;
                bool fileRetired = false;
                if (flushFileHandle != nullptr)
                {
                    flushLease = DiskFileOpLease::tryAcquire(flushFileHandle);
                    fileRetired = !flushLease;
                }
                // Repurpose the existing list node into kFlush and splice it (or drop if retiring) BEFORE running
                // transfer->finish() so an onComplete callback that calls discardPages()+purgeRetiredFlushes() sees
                // the queued flush immediately and never deadlocks waiting on pendingFlushQueueOps.
                auto& p = node.front();
                p.kind = QueueKind::kFlush;
                p.flushOpLease = std::move(flushLease);
                p.flushSlot = flushSlot;
                p.flushPage = std::move(page);
                p.flushSeq = w.writeSeq;
                p.flushAttempt = 0;
                p.isChunkedDirectFallback = false;
                p.task = 0;
                p.offset = 0;
                p.length = 0;
                p.queued = std::chrono::steady_clock::now();
                p.minDelay = std::chrono::steady_clock::duration{0};
                p.transfer.reset();
                bool spliced = false;
                if (!fileRetired)
                {
                    std::lock_guard<std::mutex> lock(mMutex);
                    if (!isFlushSlotRetired(flushSlot.get()))
                    {
                        ++mInFlight;
                        mFlush.splice(mFlush.end(), node);
                        spliced = true;
                    }
                }
                if (!spliced)
                {
                    node.clear();
                }
                mWriteBehind->releasePendingFlushQueueOp(flushSlot);
                if (spliced)
                {
                    mCv.notify_one();
                }
                finishPiece(transfer, task, /*isWrite=*/false, /*releaseTransfer=*/true);
                return;
            }
            page.reset();
            node.clear();
            finishPiece(transfer, task, /*isWrite=*/false, /*releaseTransfer=*/true);
            return;
        }
    }

    // Staging buffer unavailable: release this task's single logical reservation and fall back to a chunked direct
    // write so reads can interleave at mChunkBytes boundaries without extra node allocations.
    transfer->unconsumedStagingBytes.fetch_sub(bytes, std::memory_order_acq_rel);
    mWriteBehind->unreserveStaging(transfer->stagedInstance, bytes);

    size_t const fallbackChunks = static_cast<size_t>((transfer->numBytes + mChunkBytes - 1) / mChunkBytes);
    bool const active = mWriteBehind->fallbackStagedToDirect(w.slot, w.writeSeq, fallbackChunks, transfer->numBytes);
    if (!active)
    {
        node.clear();
        finishPiece(transfer, task, /*isWrite=*/false, /*releaseTransfer=*/true);
        return;
    }

    // Repurpose the existing list node into kWrite via noexcept splice (reuses mInFlight and transfer->remaining).
    auto& p = node.front();
    p.kind = QueueKind::kWrite;
    p.offset = 0;
    p.length = std::min(mChunkBytes, transfer->numBytes);
    p.isChunkedDirectFallback = true;
    p.queued = std::chrono::steady_clock::now();
    p.minDelay = std::chrono::steady_clock::duration{0};
    transfer.reset();
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mWrites.splice(mWrites.end(), node);
    }
    mCv.notify_one();
}

void DiskIoPoolCore::runStageTaskInline(std::shared_ptr<DiskIoTransfer> const& transfer, size_t task) noexcept
{
    auto const& w = transfer->writes[task];
    size_t const bytes = static_cast<size_t>(transfer->numBytes);
    if (w.writeSeq == 0)
    {
        transfer->unconsumedStagingBytes.fetch_sub(bytes, std::memory_order_acq_rel);
        mWriteBehind->unreserveStaging(transfer->stagedInstance, bytes);
        auto ref = transfer;
        finishPiece(ref, task, /*isWrite=*/false, /*releaseTransfer=*/false);
        return;
    }
    std::unique_ptr<std::byte[]> buf;
    try
    {
        buf = mWriteBehind->takeBuffer(bytes);
    }
    catch (std::exception const&)
    {
        buf.reset();
    }

    if (buf != nullptr)
    {
        std::shared_ptr<StagedDiskPage> page;
        try
        {
            // Transfer logical ownership from transfer to StagedDiskPage only once StagedDiskPage is constructed.
            page = std::make_shared<StagedDiskPage>(*mWriteBehind, transfer->stagedInstance, std::move(buf), bytes);
        }
        catch (std::exception const&)
        {
            // If make_shared threw before constructing StagedDiskPage, return only the physical buffer here;
            // the unified fallback block below releases the single logical reservation for this task.
            if (buf != nullptr)
            {
                mWriteBehind->returnPhysicalBuffer(std::move(buf), bytes);
            }
            page.reset();
        }
        if (page != nullptr)
        {
            transfer->unconsumedStagingBytes.fetch_sub(bytes, std::memory_order_acq_rel);
            std::memcpy(page->data(), w.src, bytes);
            bool const published
                = mWriteBehind->publishStagedPage(w.slot, w.writeSeq, page, /*reserveFlushQueueOp=*/true);
            if (published)
            {
                auto flushFileHandle = w.slot->fileHandle != nullptr ? w.slot->fileHandle : w.fileHandle;
                DiskFileOpLease flushLease;
                bool retired = false;
                if (flushFileHandle != nullptr)
                {
                    flushLease = DiskFileOpLease::tryAcquire(flushFileHandle);
                    retired = !flushLease;
                }
                bool flushQueued = false;
                if (!retired)
                {
                    std::lock_guard<std::mutex> lock(mMutex);
                    if (isFlushSlotRetired(w.slot.get()))
                    {
                        retired = true;
                    }
                    else
                    {
                        try
                        {
                            maybeInjectQueueFailure();
                            Piece fp;
                            fp.kind = QueueKind::kFlush;
                            fp.queued = std::chrono::steady_clock::now();
                            fp.flushOpLease = std::move(flushLease);
                            fp.flushSlot = w.slot;
                            fp.flushPage = page;
                            fp.flushSeq = w.writeSeq;
                            fp.flushAttempt = 0;
                            mFlush.push_back(std::move(fp));
                            ++mInFlight;
                            flushQueued = true;
                        }
                        catch (std::exception const&)
                        {
                            flushQueued = false;
                        }
                    }
                }
                if (retired)
                {
                    page.reset();
                    flushLease.reset();
                    mWriteBehind->releasePendingFlushQueueOp(w.slot);
                }
                else if (flushQueued)
                {
                    page.reset();
                    mWriteBehind->releasePendingFlushQueueOp(w.slot);
                    mCv.notify_one();
                }
                else
                {
                    // Re-acquire lease if it had been moved into temporary fp before push_back threw.
                    if (flushFileHandle != nullptr && !flushLease)
                    {
                        flushLease = DiskFileOpLease::tryAcquire(flushFileHandle);
                    }
                    mWriteBehind->releasePendingFlushQueueOp(w.slot);
                    // Runs on the caller thread (not a pool worker), so pool workers remain free to drain reads.
                    // Keep the published staged copy alive while attempting an inline flush so a double failure
                    // (flush queue OOM + pwrite error) never drops the valid new copy or exposes stale disk bytes.
                    if (flushFileHandle == nullptr || flushLease)
                    {
                        runFlushInline(w.slot, w.writeSeq, page);
                    }
                    page.reset();
                    flushLease.reset();
                }
            }
            page.reset();
            auto ref = transfer;
            finishPiece(ref, task, /*isWrite=*/false, /*releaseTransfer=*/false);
            return;
        }
    }

    // Staging buffer unavailable: release this task's single logical reservation and fall back to a direct write.
    transfer->unconsumedStagingBytes.fetch_sub(bytes, std::memory_order_acq_rel);
    mWriteBehind->unreserveStaging(transfer->stagedInstance, bytes);

    std::list<Piece> directNode;
    bool preparedWorkerNode = false;
    try
    {
        maybeInjectQueueFailure();
        Piece dp;
        dp.kind = QueueKind::kWrite;
        dp.transfer = transfer;
        dp.task = task;
        dp.offset = 0;
        dp.length = std::min(mChunkBytes, transfer->numBytes);
        dp.isChunkedDirectFallback = true;
        dp.queued = std::chrono::steady_clock::now();
        directNode.push_back(std::move(dp));
        preparedWorkerNode = true;
    }
    catch (std::exception const&)
    {
        preparedWorkerNode = false;
    }

    size_t const fallbackChunks
        = preparedWorkerNode ? static_cast<size_t>((transfer->numBytes + mChunkBytes - 1) / mChunkBytes) : size_t{1};
    bool const active = mWriteBehind->fallbackStagedToDirect(w.slot, w.writeSeq, fallbackChunks, transfer->numBytes);
    if (!active)
    {
        directNode.clear();
        auto ref = transfer;
        finishPiece(ref, task, /*isWrite=*/false, /*releaseTransfer=*/false);
        return;
    }

    if (preparedWorkerNode)
    {
        {
            std::lock_guard<std::mutex> lock(mMutex);
            // Reuse this stage piece's mInFlight slot and transfer->remaining count for the chunked fallback piece.
            mWrites.splice(mWrites.end(), directNode);
        }
        mCv.notify_one();
        return;
    }

    // Both staging and direct queue enqueue failed on caller thread: run direct write inline while honoring writer
    // cap and slot serialization; on failure, endDirectWritePiece marks the slot kFailed with zero allocation.
    runDirectWriteInline(transfer, task, 0, transfer->numBytes, /*isStagedFallback=*/true);
}

void DiskIoPoolCore::runDirectWriteInline(std::shared_ptr<DiskIoTransfer> const& transfer, size_t task, ssize_t offset,
    ssize_t length, bool isStagedFallback) noexcept
{
    auto const& w = transfer->writes[task];
    auto* ts = transfer->tryWriteTaskState(task);
    bool pieceOk = false;
    if (mWriteBehind != nullptr && w.slot != nullptr)
    {
        if (!transfer->ok.load(std::memory_order_acquire) && !isStagedFallback)
        {
            mWriteBehind->endDirectWritePiece(w.slot, w.writeSeq, /*pieceOk=*/false, /*ranPhysical=*/false);
            auto ref = transfer;
            finishPiece(ref, task, /*isWrite=*/false, /*releaseTransfer=*/false);
            return;
        }
        for (;;)
        {
            mWriteBehind->waitSlotWritable(w.slot, w.writeSeq);
            acquireInlineWriter();
            uint64_t observedEpoch = 0;
            DiskPageOpStatus const status = mWriteBehind->tryBeginDirectWritePiece(w.slot, w.writeSeq, observedEpoch);
            if (status == DiskPageOpStatus::kSuperseded)
            {
                releaseInlineWriter();
                mWriteBehind->endDirectWritePiece(w.slot, w.writeSeq, /*pieceOk=*/true, /*ranPhysical=*/false);
                auto ref = transfer;
                finishPiece(ref, task, /*isWrite=*/false, /*releaseTransfer=*/false);
                return;
            }
            if (status == DiskPageOpStatus::kStart)
            {
                break;
            }
            releaseInlineWriter();
        }
        waitWriteHold();
        mWriteBehind->invokePhysicalWriteHook(w.fd, w.pos, w.writeSeq, /*isFlush=*/false);
        bool const retired = w.fileHandle != nullptr && w.fileHandle->retired.load(std::memory_order_acquire);
        bool const unrepairable
            = mWriteBehind->isUnrepairableEmergencySlot(w.fd, w.fileGeneration, w.pos, w.fileHandle.get());
        pieceOk = !retired && !unrepairable && !takeInjectedDiskWriteFailure()
            && diskWriteAll(w.fd, w.pos + offset, static_cast<std::byte const*>(w.src) + offset, length);
        mWriteBehind->endDirectWritePiece(w.slot, w.writeSeq, pieceOk, /*ranPhysical=*/true);
        if (!pieceOk)
        {
            transfer->ok.store(false, std::memory_order_release);
        }
        auto ref = transfer;
        finishPiece(ref, task, /*isWrite=*/true, /*releaseTransfer=*/false);
        return;
    }

    acquireInlineWriter();
    waitWriteHold();
    bool const retired = w.fileHandle != nullptr && w.fileHandle->retired.load(std::memory_order_acquire);
    bool const unrepairable = mWriteBehind != nullptr
        && mWriteBehind->isUnrepairableEmergencySlot(w.fd, w.fileGeneration, w.pos, w.fileHandle.get());
    if (transfer->ok.load(std::memory_order_acquire) && !unrepairable)
    {
        if (mWriteBehind != nullptr && !retired)
        {
            if (ts != nullptr)
            {
                bool const noLocalFailure
                    = !mWriteBehind->hasFailureState() || (w.fileHandle != nullptr && !w.fileHandle->hasFailureState());
                ts->recordPhysicalStart(noLocalFailure, *mWriteBehind);
            }
            mWriteBehind->invokePhysicalWriteHook(w.fd, w.pos + offset, transfer->submitOrder, /*isFlush=*/false);
        }
        pieceOk = !retired && !takeInjectedDiskWriteFailure()
            && diskWriteAll(w.fd, w.pos + offset, static_cast<std::byte const*>(w.src) + offset, length);
    }
    if (!pieceOk)
    {
        if (ts != nullptr)
        {
            ts->failedOrSkipped.store(true, std::memory_order_release);
        }
        transfer->ok.store(false, std::memory_order_release);
        if (mWriteBehind != nullptr && !retired && !unrepairable)
        {
            auto& mutableW = transfer->writes[task];
            bool firstFailure = false;
            {
                std::lock_guard<std::mutex> lock(transfer->untrackedFailMutex);
                if (!mutableW.untrackedFailurePinned)
                {
                    mutableW.untrackedFailurePinned = true;
                    firstFailure = true;
                }
            }
            mWriteBehind->recordUntrackedWriteFailure(w.fd, w.fileGeneration, w.pos, transfer->submitOrder,
                firstFailure ? &mutableW.failurePin : nullptr, /*isRepeatPiece=*/!firstFailure, transfer->numBytes,
                w.fileHandle);
        }
    }
    auto ref = transfer;
    finishPiece(ref, task, /*isWrite=*/true, /*releaseTransfer=*/false);
}

void DiskIoPoolCore::runReadInline(
    std::shared_ptr<DiskIoTransfer> const& transfer, size_t task, ssize_t offset, ssize_t length) noexcept
{
    auto const& r = transfer->reads[task];
    bool pieceOk = false;
    if (mWriteBehind != nullptr && r.pin != nullptr)
    {
        if (transfer->ok.load(std::memory_order_acquire))
        {
            std::shared_ptr<StagedDiskPage> staged;
            DiskReadBeginStatus status = DiskReadBeginStatus::kReadFromDisk;
            for (;;)
            {
                uint64_t observedEpoch = 0;
                status = mWriteBehind->tryBeginReadTask(
                    r.fd, r.pos, *r.pin, staged, observedEpoch, r.fileGeneration, r.fileHandle, transfer->numBytes);
                if (status != DiskReadBeginStatus::kWaitOlder)
                {
                    break;
                }
                mWriteBehind->waitSlotReadable(r.fd, r.pos);
            }
            if (status == DiskReadBeginStatus::kServeFromStaged)
            {
                std::memcpy(
                    static_cast<std::byte*>(r.dst) + offset, staged->data() + offset, static_cast<size_t>(length));
                staged.reset();
                pieceOk = true;
            }
            else if (status == DiskReadBeginStatus::kReadFromDisk)
            {
                bool const retired = r.fileHandle != nullptr && r.fileHandle->retired.load(std::memory_order_acquire);
                pieceOk
                    = !retired && diskReadAll(r.fd, r.pos + offset, static_cast<std::byte*>(r.dst) + offset, length);
            }
            else
            {
                pieceOk = false;
            }
        }
        mWriteBehind->endReadTaskPiece(*r.pin);
    }
    else if (transfer->ok.load(std::memory_order_acquire))
    {
        bool const retired = r.fileHandle != nullptr && r.fileHandle->retired.load(std::memory_order_acquire);
        if (retired
            || (mWriteBehind != nullptr
                && !mWriteBehind->checkUntrackedReadAllowed(r.fd, r.pos, r.fileGeneration, r.fileHandle)))
        {
            pieceOk = false;
        }
        else
        {
            pieceOk = diskReadAll(r.fd, r.pos + offset, static_cast<std::byte*>(r.dst) + offset, length);
        }
    }

    if (!pieceOk)
    {
        transfer->ok.store(false, std::memory_order_release);
    }
    auto ref = transfer;
    finishPiece(ref, task, /*isWrite=*/false, /*releaseTransfer=*/false);
}

bool DiskIoPoolCore::executeReadPieceWorker(std::list<Piece>& node) noexcept
{
    auto& piece = node.front();
    auto const& r = piece.transfer->reads[piece.task];
    if (!piece.transfer->ok.load(std::memory_order_acquire))
    {
        if (mWriteBehind != nullptr && r.pin != nullptr)
        {
            mWriteBehind->endReadTaskPiece(*r.pin);
        }
        return true;
    }

    bool pieceOk = false;
    if (mWriteBehind != nullptr && r.pin != nullptr)
    {
        std::shared_ptr<StagedDiskPage> staged;
        uint64_t observedEpoch = 0;
        DiskReadBeginStatus const status = mWriteBehind->tryBeginReadTask(
            r.fd, r.pos, *r.pin, staged, observedEpoch, r.fileGeneration, r.fileHandle, piece.transfer->numBytes);
        if (status == DiskReadBeginStatus::kWaitOlder)
        {
            parkBlockedPiece(node, /*isWrite=*/false, observedEpoch);
            return false;
        }
        if (status == DiskReadBeginStatus::kServeFromStaged)
        {
            std::memcpy(static_cast<std::byte*>(r.dst) + piece.offset, staged->data() + piece.offset,
                static_cast<size_t>(piece.length));
            staged.reset();
            pieceOk = true;
        }
        else if (status == DiskReadBeginStatus::kReadFromDisk)
        {
            bool const retired = r.fileHandle != nullptr && r.fileHandle->retired.load(std::memory_order_acquire);
            pieceOk = !retired
                && diskReadAll(r.fd, r.pos + piece.offset, static_cast<std::byte*>(r.dst) + piece.offset, piece.length);
        }
        else
        {
            pieceOk = false;
        }
        mWriteBehind->endReadTaskPiece(*r.pin);
    }
    else
    {
        bool const retired = r.fileHandle != nullptr && r.fileHandle->retired.load(std::memory_order_acquire);
        if (retired
            || (mWriteBehind != nullptr
                && !mWriteBehind->checkUntrackedReadAllowed(r.fd, r.pos, r.fileGeneration, r.fileHandle)))
        {
            pieceOk = false;
        }
        else
        {
            pieceOk
                = diskReadAll(r.fd, r.pos + piece.offset, static_cast<std::byte*>(r.dst) + piece.offset, piece.length);
        }
    }

    if (!pieceOk)
    {
        piece.transfer->ok.store(false, std::memory_order_release);
    }
    return true;
}

bool DiskIoPoolCore::executeDirectWritePieceWorker(std::list<Piece>& node) noexcept
{
    auto& piece = node.front();
    auto const& w = piece.transfer->writes[piece.task];
    auto* ts = piece.transfer->tryWriteTaskState(piece.task);

    if (mWriteBehind != nullptr && w.slot != nullptr)
    {
        size_t const remainingAfterThis = piece.isChunkedDirectFallback
            ? static_cast<size_t>(
                (piece.transfer->numBytes - (piece.offset + piece.length) + mChunkBytes - 1) / mChunkBytes)
            : 0;
        auto drainRemaining = [&](bool okVal) noexcept
        {
            for (size_t i = 0; i < remainingAfterThis; ++i)
            {
                mWriteBehind->endDirectWritePiece(w.slot, w.writeSeq, okVal, /*ranPhysical=*/false);
            }
        };
        if (!piece.transfer->ok.load(std::memory_order_acquire) && !piece.isChunkedDirectFallback)
        {
            mWriteBehind->endDirectWritePiece(w.slot, w.writeSeq, /*pieceOk=*/false, /*ranPhysical=*/false);
            drainRemaining(false);
            return true;
        }
        uint64_t observedEpoch = 0;
        DiskPageOpStatus const status = mWriteBehind->tryBeginDirectWritePiece(w.slot, w.writeSeq, observedEpoch);
        if (status == DiskPageOpStatus::kWaitOlder)
        {
            parkBlockedPiece(node, /*isWrite=*/true, observedEpoch);
            return false;
        }
        if (status == DiskPageOpStatus::kSuperseded)
        {
            mWriteBehind->endDirectWritePiece(w.slot, w.writeSeq, /*pieceOk=*/true, /*ranPhysical=*/false);
            drainRemaining(true);
            return true;
        }
        waitWriteHold();
        mWriteBehind->invokePhysicalWriteHook(w.fd, w.pos + piece.offset, w.writeSeq, /*isFlush=*/false);
        bool const retired = w.fileHandle != nullptr && w.fileHandle->retired.load(std::memory_order_acquire);
        bool const unrepairable
            = mWriteBehind->isUnrepairableEmergencySlot(w.fd, w.fileGeneration, w.pos, w.fileHandle.get());
        bool const pieceOk = !retired && !unrepairable && !takeInjectedDiskWriteFailure()
            && diskWriteAll(
                w.fd, w.pos + piece.offset, static_cast<std::byte const*>(w.src) + piece.offset, piece.length);
        mWriteBehind->endDirectWritePiece(w.slot, w.writeSeq, pieceOk, /*ranPhysical=*/true);
        if (!pieceOk)
        {
            piece.transfer->ok.store(false, std::memory_order_release);
            drainRemaining(false);
            return true;
        }
        if (piece.isChunkedDirectFallback && piece.offset + piece.length < piece.transfer->numBytes)
        {
            piece.offset += piece.length;
            piece.length = std::min(mChunkBytes, piece.transfer->numBytes - piece.offset);
            requeueDirectFallbackPiece(node);
            return false;
        }
        return true;
    }

    waitWriteHold();
    bool pieceOk = false;
    bool const retired = w.fileHandle != nullptr && w.fileHandle->retired.load(std::memory_order_acquire);
    bool const unrepairable = mWriteBehind != nullptr
        && mWriteBehind->isUnrepairableEmergencySlot(w.fd, w.fileGeneration, w.pos, w.fileHandle.get());
    if (piece.transfer->ok.load(std::memory_order_acquire) && !unrepairable)
    {
        if (mWriteBehind != nullptr && !retired)
        {
            if (ts != nullptr)
            {
                bool const noLocalFailure
                    = !mWriteBehind->hasFailureState() || (w.fileHandle != nullptr && !w.fileHandle->hasFailureState());
                ts->recordPhysicalStart(noLocalFailure, *mWriteBehind);
            }
            mWriteBehind->invokePhysicalWriteHook(
                w.fd, w.pos + piece.offset, piece.transfer->submitOrder, /*isFlush=*/false);
        }
        pieceOk = !retired && !takeInjectedDiskWriteFailure()
            && diskWriteAll(
                w.fd, w.pos + piece.offset, static_cast<std::byte const*>(w.src) + piece.offset, piece.length);
    }
    if (!pieceOk)
    {
        if (ts != nullptr)
        {
            ts->failedOrSkipped.store(true, std::memory_order_release);
        }
        piece.transfer->ok.store(false, std::memory_order_release);
        if (mWriteBehind != nullptr && !retired && !unrepairable)
        {
            auto& mutableW = piece.transfer->writes[piece.task];
            bool firstFailure = false;
            {
                std::lock_guard<std::mutex> lock(piece.transfer->untrackedFailMutex);
                if (!mutableW.untrackedFailurePinned)
                {
                    mutableW.untrackedFailurePinned = true;
                    firstFailure = true;
                }
            }
            mWriteBehind->recordUntrackedWriteFailure(w.fd, w.fileGeneration, w.pos, piece.transfer->submitOrder,
                firstFailure ? &mutableW.failurePin : nullptr, /*isRepeatPiece=*/!firstFailure,
                piece.transfer->numBytes, w.fileHandle);
        }
    }
    return true;
}

bool DiskIoPoolCore::executeFlushPieceWorker(std::list<Piece>& node) noexcept
{
    auto& piece = node.front();
    uint64_t observedEpoch = 0;
    DiskPageOpStatus const status = mWriteBehind->tryBeginFlush(
        piece.flushSlot, piece.flushSeq, piece.flushPage.get(), observedEpoch, /*reservePendingQueueOpOnWait=*/true);
    if (status == DiskPageOpStatus::kSuperseded)
    {
        return true;
    }
    if (status == DiskPageOpStatus::kWaitOlder)
    {
        parkBlockedPiece(node, /*isWrite=*/true, observedEpoch);
        return false;
    }

    waitWriteHold();
    ssize_t const totalBytes = static_cast<ssize_t>(piece.flushPage->size());
    ssize_t const chunkLen = std::min(mChunkBytes, std::max<ssize_t>(0, totalBytes - piece.offset));
    mWriteBehind->invokePhysicalWriteHook(
        piece.flushSlot->key.fd, piece.flushSlot->key.pos + piece.offset, piece.flushSeq, /*isFlush=*/true);
    bool const retired = piece.flushSlot->retiring.load(std::memory_order_acquire)
        || piece.flushSlot->erased.load(std::memory_order_acquire)
        || (piece.flushSlot->fileHandle != nullptr
            && piece.flushSlot->fileHandle->retired.load(std::memory_order_acquire));
    if (retired)
    {
        mWriteBehind->endFlush(piece.flushSlot, piece.flushSeq, piece.flushPage.get(), /*written=*/false,
            /*permanentFailure=*/false);
        return true;
    }
    bool const ok = !takeInjectedDiskWriteFailure()
        && diskWriteAll(piece.flushSlot->key.fd, piece.flushSlot->key.pos + piece.offset,
            piece.flushPage->data() + piece.offset, chunkLen);

    if (!ok
        && (piece.flushSlot->retiring.load(std::memory_order_acquire)
            || piece.flushSlot->erased.load(std::memory_order_acquire)
            || (piece.flushSlot->fileHandle != nullptr
                && piece.flushSlot->fileHandle->retired.load(std::memory_order_acquire))))
    {
        mWriteBehind->endFlush(piece.flushSlot, piece.flushSeq, piece.flushPage.get(), /*written=*/false,
            /*permanentFailure=*/false);
        return true;
    }

    if (ok)
    {
        piece.offset += chunkLen;
        if (piece.offset < totalBytes)
        {
            mWriteBehind->endFlush(piece.flushSlot, piece.flushSeq, piece.flushPage.get(), /*written=*/false,
                /*permanentFailure=*/false, /*keepPendingQueueOp=*/true);
            requeueFlushPiece(node, std::chrono::steady_clock::duration{0});
            return false;
        }
        mWriteBehind->endFlush(piece.flushSlot, piece.flushSeq, piece.flushPage.get(), /*written=*/true,
            /*permanentFailure=*/false);
        return true;
    }

    ++piece.flushAttempt;
    uint32_t maxAttempts = kDefaultMaxFlushAttempts;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        maxAttempts = mMaxFlushAttempts;
    }

    if (piece.flushAttempt < maxAttempts)
    {
        mWriteBehind->endFlush(piece.flushSlot, piece.flushSeq, piece.flushPage.get(), /*written=*/false,
            /*permanentFailure=*/false, /*keepPendingQueueOp=*/true);
        requeueFlushRetry(node);
        return false;
    }

    TLLM_LOG_ERROR(
        "[kvCacheManagerV2Utils] async write-behind flush failed after %u attempt(s); keeping staged copy readable\n",
        piece.flushAttempt);
    mWriteBehind->endFlush(piece.flushSlot, piece.flushSeq, piece.flushPage.get(), /*written=*/false,
        /*permanentFailure=*/true);
    return true;
}

void DiskIoPoolCore::runWorker() noexcept
{
    std::list<Piece> node;
    for (;;)
    {
        bool isWrite = false;
        {
            std::unique_lock<std::mutex> lock(mMutex);
            auto now = std::chrono::steady_clock::now();
            while (!mStopping && !hasWorkLocked(now))
            {
                if (!canStartWriteLocked() || (mFlush.empty() && mBackground.empty()))
                {
                    mCv.wait(lock);
                }
                else
                {
                    auto earliest = std::chrono::steady_clock::time_point::max();
                    if (!mFlush.empty())
                    {
                        earliest = std::min(earliest, earliestFlushReadyAtLocked());
                    }
                    if (!mBackground.empty())
                    {
                        earliest = std::min(earliest, mBackground.front().queued + mBackgroundDelay);
                    }
                    mCv.wait_until(lock, earliest);
                }
                now = std::chrono::steady_clock::now();
            }
            if (mStopping && !hasWorkLocked(now))
            {
                return;
            }
            popNextPieceLocked(now, node, isWrite);
            if (isWrite)
            {
                ++mWritersRunning;
                mPeakWriters = std::max(mPeakWriters, mWritersRunning);
            }
        }

        QueueKind const kind = node.front().kind;
        if (kind == QueueKind::kStage)
        {
            runStageTaskWorker(node);
            continue;
        }
        if (kind == QueueKind::kRead)
        {
            if (executeReadPieceWorker(node))
            {
                size_t const task = node.front().task;
                auto transfer = std::move(node.front().transfer);
                node.clear();
                finishPiece(transfer, task, /*isWrite=*/false, /*releaseTransfer=*/true);
            }
            continue;
        }
        if (kind == QueueKind::kFlush)
        {
            if (executeFlushPieceWorker(node))
            {
                // Release StagedDiskPage and DiskPageSlotState outside mMutex before decrementing mInFlight.
                node.clear();
                finishFlushPiece(/*isWrite=*/true);
            }
            continue;
        }
        if (executeDirectWritePieceWorker(node))
        {
            size_t const task = node.front().task;
            auto transfer = std::move(node.front().transfer);
            node.clear();
            finishPiece(transfer, task, /*isWrite=*/true, /*releaseTransfer=*/true);
        }
    }
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
