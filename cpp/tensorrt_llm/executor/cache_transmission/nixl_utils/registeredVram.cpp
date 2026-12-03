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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/registeredVram.h"

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceMessage.h"

#include <limits>
#include <system_error>
#include <utility>

namespace tensorrt_llm::executor::kv_cache
{

namespace
{
constexpr auto kMaxAddress = std::numeric_limits<std::uint64_t>::max();

void checkPthread(int result, char const* what)
{
    if (result != 0)
    {
        throw std::system_error(result, std::generic_category(), what);
    }
}
} // namespace

RegisteredVram::WriterPreferringLock::WriterPreferringLock()
{
    pthread_rwlockattr_t attr;
    checkPthread(pthread_rwlockattr_init(&attr), "pthread_rwlockattr_init");
    checkPthread(pthread_rwlockattr_setkind_np(&attr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP),
        "pthread_rwlockattr_setkind_np");
    checkPthread(pthread_rwlock_init(&mLock, &attr), "pthread_rwlock_init");
    pthread_rwlockattr_destroy(&attr);
}

RegisteredVram::WriterPreferringLock::~WriterPreferringLock()
{
    pthread_rwlock_destroy(&mLock);
}

void RegisteredVram::WriterPreferringLock::lock()
{
    checkPthread(pthread_rwlock_wrlock(&mLock), "pthread_rwlock_wrlock");
}

void RegisteredVram::WriterPreferringLock::unlock()
{
    pthread_rwlock_unlock(&mLock);
}

void RegisteredVram::WriterPreferringLock::lock_shared()
{
    checkPthread(pthread_rwlock_rdlock(&mLock), "pthread_rwlock_rdlock");
}

bool RegisteredVram::WriterPreferringLock::try_lock_shared()
{
    return pthread_rwlock_tryrdlock(&mLock) == 0;
}

void RegisteredVram::WriterPreferringLock::unlock_shared()
{
    pthread_rwlock_unlock(&mLock);
}

RegisteredVram::ReadGuard::ReadGuard(std::shared_lock<WriterPreferringLock> lock, Regions const& regions)
    : mLock(std::move(lock))
    , mRegions(&regions)
{
}

bool RegisteredVram::ReadGuard::covers(bounce::BounceScatterRun const& run, std::uint32_t deviceId) const
{
    if (run.count == 0)
    {
        return false;
    }
    std::uint64_t const steps = run.count - 1;
    if (steps != 0 && run.dstStride > (kMaxAddress - run.dstAddr) / steps)
    {
        return false; // the last piece's address overflows
    }
    std::uint64_t const lastPieceAddr = run.dstAddr + steps * run.dstStride;
    if (run.pieceSize > kMaxAddress - lastPieceAddr)
    {
        return false; // the last piece's end overflows
    }
    // A run whose whole destination span is registered, the common case, takes one lookup.
    if (coversRange(*mRegions, run.dstAddr, lastPieceAddr - run.dstAddr + run.pieceSize, deviceId))
    {
        return true;
    }
    for (std::uint64_t piece = 0; piece <= steps; ++piece)
    {
        if (!coversRange(*mRegions, run.dstAddr + piece * run.dstStride, run.pieceSize, deviceId))
        {
            return false;
        }
    }
    return true;
}

bool RegisteredVram::coversRange(
    Regions const& regions, std::uint64_t address, std::uint64_t length, std::uint32_t deviceId)
{
    auto it = regions.upper_bound(address);
    if (it == regions.begin())
    {
        return false;
    }
    --it;
    while (true)
    {
        auto const& region = it->second;
        auto const offset = address - it->first;
        if (region.deviceId != deviceId || offset >= region.bytes)
        {
            return false;
        }
        auto const available = region.bytes - offset;
        if (length <= available)
        {
            return true;
        }
        address += available;
        length -= available;
        ++it;
        if (it == regions.end() || it->first != address)
        {
            return false;
        }
    }
}

void RegisteredVram::add(RegisterDescs const& descs)
{
    if (descs.getType() != MemoryType::kVRAM)
    {
        return;
    }
    std::unique_lock<WriterPreferringLock> lock(mLock);
    for (auto const& desc : descs.getDescs())
    {
        mRegions.insert_or_assign(desc.getAddr(), Region{desc.getLen(), desc.getDeviceId()});
    }
}

void RegisteredVram::remove(RegisterDescs const& descs)
{
    if (descs.getType() != MemoryType::kVRAM)
    {
        return;
    }
    std::unique_lock<WriterPreferringLock> lock(mLock);
    for (auto const& desc : descs.getDescs())
    {
        mRegions.erase(desc.getAddr());
    }
}

RegisteredVram::ReadGuard RegisteredVram::read() const
{
    return ReadGuard(std::shared_lock<WriterPreferringLock>(mLock), mRegions);
}

std::optional<RegisteredVram::ReadGuard> RegisteredVram::tryRead() const
{
    std::shared_lock<WriterPreferringLock> lock(mLock, std::try_to_lock);
    if (!lock.owns_lock())
    {
        return std::nullopt;
    }
    return ReadGuard(std::move(lock), mRegions);
}

} // namespace tensorrt_llm::executor::kv_cache
