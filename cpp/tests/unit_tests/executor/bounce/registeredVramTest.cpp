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

// Which scatter destinations RegisteredVram covers, on synthetic addresses: no GPU and no NIXL.

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/registeredVram.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceMessage.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <limits>
#include <optional>
#include <thread>

namespace b = tensorrt_llm::executor::kv_cache::bounce;
namespace kvc = tensorrt_llm::executor::kv_cache;

namespace
{
constexpr std::uint64_t kMaxAddress = std::numeric_limits<std::uint64_t>::max();

kvc::RegisterDescs descs(kvc::MemoryType type, std::uintptr_t address, std::size_t bytes, std::uint32_t deviceId = 0)
{
    return kvc::RegisterDescs{type, {kvc::MemoryDesc{address, bytes, deviceId}}};
}

void addVram(kvc::RegisteredVram& vram, std::uintptr_t address, std::size_t bytes, std::uint32_t deviceId = 0)
{
    vram.add(descs(kvc::MemoryType::kVRAM, address, bytes, deviceId));
}

// `count` pieces of `pieceSize` bytes at dstAddr + i * dstStride.
b::BounceScatterRun run(
    std::uint64_t dstAddr, std::uint32_t pieceSize, std::uint32_t count = 1, std::uint64_t dstStride = 0)
{
    return b::BounceScatterRun{/*bounceOffset=*/0, dstAddr, dstStride, /*bounceStride=*/pieceSize, pieceSize, count};
}

bool covers(kvc::RegisteredVram const& vram, b::BounceScatterRun const& r, std::uint32_t deviceId = 0)
{
    return vram.read().covers(r, deviceId);
}
} // namespace

TEST(RegisteredVram, CoversRunsInsideARegistration)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x1000);
    EXPECT_TRUE(covers(vram, run(0x1000, 0x1000)));
    EXPECT_TRUE(covers(vram, run(0x1800, 0x100, /*count=*/4, /*dstStride=*/0x200)));
    EXPECT_FALSE(covers(vram, run(0x1000, 0x1001)));                                  // one byte past the end
    EXPECT_FALSE(covers(vram, run(0x0FFF, 0x10)));                                    // starts before it
    EXPECT_FALSE(covers(vram, run(0x1800, 0x100, /*count=*/5, /*dstStride=*/0x200))); // last piece outside
}

// Every piece is checked, not only the first and the last.
TEST(RegisteredVram, UnregisteredMiddlePieceIsNotCovered)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x100);
    addVram(vram, 0x5000, 0x100);
    EXPECT_FALSE(covers(vram, run(0x1000, 0x100, /*count=*/3, /*dstStride=*/0x2000)));
    addVram(vram, 0x3000, 0x100);
    EXPECT_TRUE(covers(vram, run(0x1000, 0x100, /*count=*/3, /*dstStride=*/0x2000)));
}

// With count >= 3, the wrapped last piece lands back inside the registration, so a check of the span from
// the first to the last piece would pass although the middle piece is far outside it.
TEST(RegisteredVram, StrideThatWrapsTheAddressSpaceIsRejected)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x1000);
    std::uint64_t const halfSpace = 1ULL << 63;
    EXPECT_FALSE(covers(vram, run(0x1000, 64, /*count=*/3, /*dstStride=*/halfSpace + 32)));
    EXPECT_TRUE(covers(vram, run(0x1000, 64, /*count=*/3, /*dstStride=*/64)));
}

// With count == 2, the second piece's address wraps to a registered address below the first.
TEST(RegisteredVram, TwoPieceStrideThatWrapsIsRejected)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x2000);
    std::uint64_t const wrapsToPreviousPage = kMaxAddress - 0x1000 + 1; // 0x2000 + stride == 0x1000 (mod 2^64)
    EXPECT_FALSE(covers(vram, run(0x2000, 16, /*count=*/2, /*dstStride=*/wrapsToPreviousPage)));
}

// The last piece starts below 2^64 but ends past it. With a base below the piece size, the wrapped span from
// the first piece is short and registered, so only the end-overflow check rejects the run.
TEST(RegisteredVram, LastPieceThatEndsPastTheAddressSpaceIsRejected)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x10, 0x1000);
    std::uint64_t const toTheTop = kMaxAddress - 0x10 - 7; // the last piece starts at 2^64 - 8
    EXPECT_FALSE(covers(vram, run(0x10, 0x100, /*count=*/2, /*dstStride=*/toTheTop)));
}

TEST(RegisteredVram, OtherDeviceIsNotCovered)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x1000, /*deviceId=*/0);
    EXPECT_TRUE(covers(vram, run(0x1000, 0x100), /*deviceId=*/0));
    EXPECT_FALSE(covers(vram, run(0x1000, 0x100), /*deviceId=*/1));
}

TEST(RegisteredVram, GapBetweenRegistrationsIsNotCovered)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x100);
    addVram(vram, 0x1200, 0x200);
    EXPECT_FALSE(covers(vram, run(0x1000, 0x300)));
    EXPECT_FALSE(covers(vram, run(0x1100, 0x100))); // entirely inside the gap
    EXPECT_TRUE(covers(vram, run(0x1200, 0x200)));
}

TEST(RegisteredVram, AdjacentRegistrationsAreCrossed)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x100);
    addVram(vram, 0x1100, 0x100);
    EXPECT_TRUE(covers(vram, run(0x1000, 0x200)));
    EXPECT_TRUE(covers(vram, run(0x10F0, 0x20)));
    EXPECT_FALSE(covers(vram, run(0x1000, 0x201)));
}

// Adjacent registrations on different devices are not crossed.
TEST(RegisteredVram, AdjacentRegistrationOnOtherDeviceIsNotCrossed)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x100, /*deviceId=*/0);
    addVram(vram, 0x1100, 0x100, /*deviceId=*/1);
    EXPECT_FALSE(covers(vram, run(0x1000, 0x200), /*deviceId=*/0));
}

TEST(RegisteredVram, RunWithoutPiecesIsRejected)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x1000);
    EXPECT_FALSE(covers(vram, run(0x1000, 0x100, /*count=*/0)));
}

TEST(RegisteredVram, HostMemoryIsNotRecorded)
{
    kvc::RegisteredVram vram;
    vram.add(descs(kvc::MemoryType::kDRAM, 0x1000, 0x1000));
    EXPECT_FALSE(covers(vram, run(0x1000, 0x100)));

    addVram(vram, 0x8000, 0x1000);
    vram.remove(descs(kvc::MemoryType::kDRAM, 0x8000, 0x1000));
    EXPECT_TRUE(covers(vram, run(0x8000, 0x100)));
}

TEST(RegisteredVram, RemovedRegistrationIsNotCovered)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x1000);
    addVram(vram, 0x4000, 0x1000);
    vram.remove(descs(kvc::MemoryType::kVRAM, 0x1000, 0x1000));
    EXPECT_FALSE(covers(vram, run(0x1000, 0x100)));
    EXPECT_TRUE(covers(vram, run(0x4000, 0x100)));
}

// Registrations are recorded by start address: registering a start again replaces its length, and one
// removal forgets the start. Both can only leave memory uncovered.
TEST(RegisteredVram, SameStartRegistrationsFailClosed)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x400);
    addVram(vram, 0x1000, 0x100);
    EXPECT_TRUE(covers(vram, run(0x1000, 0x100)));
    EXPECT_FALSE(covers(vram, run(0x1000, 0x400)));

    addVram(vram, 0x1000, 0x400);
    vram.remove(descs(kvc::MemoryType::kVRAM, 0x1000, 0x400));
    EXPECT_FALSE(covers(vram, run(0x1000, 0x100)));
}

// A run that starts in a registration nested inside a larger one is checked against the nested one only, so
// it may be rejected although the outer registration covers it; it is never accepted beyond a registration.
TEST(RegisteredVram, NestedRegistrationsFailClosed)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x1000);
    addVram(vram, 0x1400, 0x100);
    EXPECT_TRUE(covers(vram, run(0x1000, 0x800)));  // starts in the outer registration
    EXPECT_TRUE(covers(vram, run(0x1480, 0x80)));   // inside the nested one
    EXPECT_FALSE(covers(vram, run(0x1480, 0x180))); // leaves the nested one: rejected
}

// remove() waits for every ReadGuard, so a registration cannot disappear under a reader that checked it.
TEST(RegisteredVram, RemoveWaitsForReaders)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x1000);
    std::optional<kvc::RegisteredVram::ReadGuard> guard(vram.read());
    ASSERT_TRUE(guard->covers(run(0x1000, 0x100), 0));
    auto removed
        = std::async(std::launch::async, [&vram] { vram.remove(descs(kvc::MemoryType::kVRAM, 0x1000, 0x1000)); });
    EXPECT_EQ(removed.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout)
        << "remove() returned while a reader held a guard";
    EXPECT_TRUE(guard->covers(run(0x1000, 0x100), 0));
    guard.reset();
    ASSERT_EQ(removed.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_FALSE(covers(vram, run(0x1000, 0x100)));
}

// A waiting remove() holds back new readers, so a steady stream of scatters cannot starve it.
TEST(RegisteredVram, WaitingRemoveHoldsBackNewReaders)
{
    kvc::RegisteredVram vram;
    addVram(vram, 0x1000, 0x1000);
    // Declared before the guard, so on an early return the guard is dropped before these wait.
    std::future<void> removed;
    std::future<bool> laterReader;
    std::optional<kvc::RegisteredVram::ReadGuard> guard(vram.read());
    ASSERT_TRUE(vram.tryRead().has_value()) << "a reader was held back with no writer waiting";
    removed = std::async(std::launch::async, [&vram] { vram.remove(descs(kvc::MemoryType::kVRAM, 0x1000, 0x1000)); });
    // remove() cannot finish while the guard is held; once it waits, no new reader gets in. The
    // deadline only guards against a hang.
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (vram.tryRead().has_value() && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::yield();
    }
    ASSERT_FALSE(vram.tryRead().has_value()) << "new readers overtake a waiting remove()";
    // The guard is taken and dropped on the reader's own thread.
    laterReader = std::async(std::launch::async, [&vram] { return covers(vram, run(0x1000, 0x100)); });
    guard.reset();
    ASSERT_EQ(removed.wait_for(std::chrono::seconds(30)), std::future_status::ready);
    ASSERT_EQ(laterReader.wait_for(std::chrono::seconds(30)), std::future_status::ready);
    EXPECT_FALSE(laterReader.get()) << "the reader ran before the removal";
}
