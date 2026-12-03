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

#pragma once

#include "tensorrt_llm/executor/transferAgent.h"

#include <pthread.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>

namespace tensorrt_llm::executor::kv_cache
{

namespace bounce
{
struct BounceScatterRun;
} // namespace bounce

//! The VRAM an agent has registered for transfers: the only memory a bounce scatter may write. A
//! standard NIXL peer can already write it.
//!
//! Registrations are recorded by start address. Registering a start address again replaces the
//! recorded length and device, and removing a start address forgets it however often it was
//! registered. Coverage never extends past a recorded registration, so these cases can only make a
//! destination uncovered, never cover memory that is not registered.
class RegisteredVram
{
    struct Region
    {
        std::size_t bytes;
        std::uint32_t deviceId;
    };

    using Regions = std::map<std::uintptr_t, Region>;

    //! A reader-writer lock on which a waiting writer blocks new readers, so a steady stream of
    //! readers cannot starve add() and remove().
    class WriterPreferringLock
    {
    public:
        WriterPreferringLock();
        ~WriterPreferringLock();
        WriterPreferringLock(WriterPreferringLock const&) = delete;
        WriterPreferringLock& operator=(WriterPreferringLock const&) = delete;

        void lock();
        void unlock();
        void lock_shared();
        bool try_lock_shared();
        void unlock_shared();

    private:
        pthread_rwlock_t mLock;
    };

public:
    //! Shared access to the registry. Registrations cannot be added or removed while a guard is alive.
    class ReadGuard
    {
    public:
        //! True when every piece of `run` (dstAddr + i * dstStride for i < count, pieceSize bytes each)
        //! lies in VRAM registered on `deviceId`; adjacent registrations may be crossed, gaps may not.
        //! False for a run with no pieces or whose addresses overflow. Nested or overlapping
        //! registrations can make it false for registered memory (fail closed), never true for
        //! unregistered memory.
        [[nodiscard]] bool covers(bounce::BounceScatterRun const& run, std::uint32_t deviceId) const;

    private:
        friend class RegisteredVram;

        ReadGuard(std::shared_lock<WriterPreferringLock> lock, Regions const& regions);

        std::shared_lock<WriterPreferringLock> mLock;
        Regions const* mRegions;
    };

    //! Record the VRAM descriptors of `descs`; other memory types are ignored. Waits for every ReadGuard.
    void add(RegisterDescs const& descs);

    //! Forget the VRAM registrations starting at the addresses of `descs`. Waits for every ReadGuard.
    void remove(RegisterDescs const& descs);

    [[nodiscard]] ReadGuard read() const;

    //! A guard unless add() or remove() holds the registry or waits for it. Never blocks. For tests,
    //! which use it to see that a writer is waiting.
    [[nodiscard]] std::optional<ReadGuard> tryRead() const;

private:
    //! True when [address, address + length) lies in registrations on `deviceId`, possibly spanning
    //! adjacent ones. The caller guarantees that address + length does not overflow.
    [[nodiscard]] static bool coversRange(
        Regions const& regions, std::uint64_t address, std::uint64_t length, std::uint32_t deviceId);

    mutable WriterPreferringLock mLock;
    Regions mRegions;
};

} // namespace tensorrt_llm::executor::kv_cache
