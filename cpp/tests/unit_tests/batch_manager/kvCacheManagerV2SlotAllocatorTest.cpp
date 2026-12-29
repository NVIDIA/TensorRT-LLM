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

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/exceptions.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storage/core.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace
{
thread_local bool gFailAllHostAllocs = false;
thread_local size_t gAllowHostAllocsBeforeFail = 0;
thread_local size_t gInjectedAllocFailures = 0;

struct ScopedFailHostAllocs
{
    explicit ScopedFailHostAllocs(size_t allowBeforeFail = 0) noexcept
    {
        gAllowHostAllocsBeforeFail = allowBeforeFail;
        gFailAllHostAllocs = true;
    }

    ~ScopedFailHostAllocs() noexcept
    {
        gFailAllHostAllocs = false;
        gAllowHostAllocsBeforeFail = 0;
    }
};

bool shouldFailHostAlloc() noexcept
{
    if (!gFailAllHostAllocs)
    {
        return false;
    }
    if (gAllowHostAllocsBeforeFail > 0)
    {
        --gAllowHostAllocsBeforeFail;
        return false;
    }
    ++gInjectedAllocFailures;
    return true;
}
} // namespace

void* operator new(std::size_t size)
{
    if (shouldFailHostAlloc())
    {
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(size == 0 ? 1 : size))
    {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t size, std::nothrow_t const&) noexcept
{
    if (shouldFailHostAlloc())
    {
        return nullptr;
    }
    return std::malloc(size == 0 ? 1 : size);
}

void operator delete(void* ptr) noexcept
{
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept
{
    std::free(ptr);
}

void operator delete(void* ptr, std::nothrow_t const&) noexcept
{
    std::free(ptr);
}

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

std::vector<Slot> allocateSlots(SlotAllocator& allocator, std::size_t count)
{
    std::vector<Slot> slots;
    slots.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        slots.push_back(allocator.allocate());
    }
    return slots;
}

// Release slots[first, last). Slot's implicit move leaves the source's slot id
// intact (std::optional<SlotId> is trivially copyable), so hand ownership over
// with setSlot(), which resets the source and makes double release impossible.
void releaseSlots(
    SlotAllocator& allocator, std::vector<Slot>& slots, std::size_t first = 0, std::size_t last = SIZE_MAX)
{
    for (std::size_t i = first; i < std::min(last, slots.size()); ++i)
    {
        Slot slot;
        slot.setSlot(slots[i]);
        allocator.release(std::move(slot));
    }
}

// Pool rebalance shrinks a pool group whose new size is still above the slot-ID
// high-water mark. Regression for NVBug 6225866: finishShrink() used to compute
// the expected overflow count as numActiveSlots - targetCapacity, which goes
// negative here, so the count never matched and the shrink threw instead of
// completing. Mirrors TestSlotAllocatorShrink.test_shrink_underused_pool in
// tests/unittest/kv_cache_manager_v2_tests/test_kv_cache_manager_v2.py, which
// only covers the Python SlotAllocator.
TEST(KvCacheManagerV2SlotAllocatorTest, ShrinkUnderusedPool)
{
    SlotAllocator allocator{SlotCount{184064}};
    auto slots = allocateSlots(allocator, 2048);
    releaseSlots(allocator, slots);
    EXPECT_EQ(allocator.numActiveSlots(), 2048);

    allocator.prepareForShrink(SlotCount{122624});
    EXPECT_EQ(allocator.numOverflowSlots(), 0);

    EXPECT_TRUE(allocator.finishShrink());
    EXPECT_EQ(allocator.numSlots(), 122624);
    EXPECT_EQ(allocator.numActiveSlots(), 2048);
    EXPECT_FALSE(allocator.shrinkInProgress());
}

// The non-trivial migration path: every ID is issued, half are released, and the
// pool shrinks to half. The released overflow-range slots must be reclaimed by
// finishShrink(). Mirrors test_shrink_touched_pool.
TEST(KvCacheManagerV2SlotAllocatorTest, ShrinkTouchedPool)
{
    SlotAllocator allocator{SlotCount{16}};
    auto slots = allocateSlots(allocator, 16);
    releaseSlots(allocator, slots, 8);
    EXPECT_EQ(allocator.numActiveSlots(), 16);

    allocator.prepareForShrink(SlotCount{8});
    EXPECT_EQ(allocator.numOverflowSlots(), 8);

    EXPECT_TRUE(allocator.finishShrink());
    EXPECT_EQ(allocator.numSlots(), 8);
    EXPECT_EQ(allocator.numActiveSlots(), 8);
    EXPECT_FALSE(allocator.shrinkInProgress());

    // Leave the allocator quiescent so the debug-build destructor checks pass. release() does not
    // scan readiness, so synchronize() marks the recycled slots ready.
    releaseSlots(allocator, slots, 0, 8);
    allocator.synchronize();
}

std::vector<SlotCount> slotIds(std::vector<Slot> const& slots)
{
    std::vector<SlotCount> ids;
    for (auto const& slot : slots)
    {
        ids.push_back(slot.slotId().value());
    }
    return ids;
}

// Released slots come back in release order before fresh ids, so allocate() must scan readiness when
// it could still hand out a fresh id; once every id is issued it takes the front released slot. These
// slots carry no event, so a scanned slot is ready.
TEST(KvCacheManagerV2SlotAllocatorTest, ReusesReleasedSlotsInReleaseOrder)
{
    SlotAllocator allocator{SlotCount{4}};
    auto first = allocateSlots(allocator, 2);
    std::swap(first[0], first[1]);
    releaseSlots(allocator, first);
    auto second = allocateSlots(allocator, 4);
    EXPECT_EQ(slotIds(second), (std::vector<SlotCount>{1, 0, 2, 3}));

    std::vector<Slot> released;
    released.push_back(std::move(second[2]));
    released.push_back(std::move(second[0]));
    releaseSlots(allocator, released);
    auto third = allocateSlots(allocator, 2);
    EXPECT_EQ(slotIds(third), (std::vector<SlotCount>{2, 1}));

    releaseSlots(allocator, third);
    releaseSlots(allocator, second, 1, 2);
    releaseSlots(allocator, second, 3, 4);
    EXPECT_EQ(allocator.numOccupiedSlots(), 0);
    allocator.synchronize();
}

// SlotId is signed, so an upper-bound-only test admits negative ids, which convert to a huge
// size_t and index far outside the pool.
TEST(KvCacheManagerV2SlotAllocatorTest, RejectsSlotIdsOutsideThePool)
{
    SlotAllocator allocator{SlotCount{8}};

    EXPECT_FALSE(allocator.isValidSlotId(SlotId{-1}));
    EXPECT_FALSE(allocator.isValidSlotId(SlotId{std::numeric_limits<SlotCount>::min()}));
    EXPECT_TRUE(allocator.isValidSlotId(SlotId{0}));
    EXPECT_TRUE(allocator.isValidSlotId(SlotId{7}));
    EXPECT_FALSE(allocator.isValidSlotId(SlotId{8}));
}

TEST(KvCacheManagerV2SlotAllocatorTest, OrdinaryReleaseAndShrinkAbortDoNotAllocateUnderOom)
{
    // Releasing an issued slot under host OOM must not allocate or leak its ID.
    {
        SlotAllocator allocator{SlotCount{16}};
        Slot slot = allocator.allocate();
        ASSERT_EQ(slot.slotId().value(), 0);
        ASSERT_EQ(allocator.numOccupiedSlots(), 1);
        ASSERT_EQ(allocator.numFreeSlots(), 15);

        size_t const failuresBefore = gInjectedAllocFailures;
        bool releaseThrew = false;
        {
            ScopedFailHostAllocs oom;
            try
            {
                allocator.release(std::move(slot));
            }
            catch (...)
            {
                releaseThrew = true;
            }
        }
        EXPECT_FALSE(releaseThrew);
        EXPECT_EQ(gInjectedAllocFailures, failuresBefore);
        EXPECT_EQ(allocator.numOccupiedSlots(), 0);
        EXPECT_EQ(allocator.numFreeSlots(), 16);
        allocator.synchronize();
    }

    // allocateMultiple pre-reserves ring capacity before issuing new IDs; allow result.reserve (1st
    // allocation) and fail the 2nd allocation (ring growth) to verify allocator state stays untouched,
    // and verify subsequent releases plus abortShrink complete with zero allocations.
    {
        SlotAllocator allocator{SlotCount{64}};
        auto initial = allocateSlots(allocator, 16);
        size_t const ringFailBefore = gInjectedAllocFailures;
        bool caughtHostOom = false;
        bool caughtOther = false;
        {
            ScopedFailHostAllocs oom{/*allowBeforeFail=*/1};
            try
            {
                (void) allocator.allocateMultiple(SlotCount{32});
            }
            catch (HostOOMError const&)
            {
                caughtHostOom = true;
            }
            catch (...)
            {
                caughtOther = true;
            }
        }
        EXPECT_TRUE(caughtHostOom);
        EXPECT_FALSE(caughtOther);
        EXPECT_EQ(gInjectedAllocFailures, ringFailBefore + 1);
        EXPECT_EQ(allocator.numActiveSlots(), 16);
        EXPECT_EQ(allocator.numOccupiedSlots(), 16);

        // Touch all 64 slots, prepare shrink to 32, release an overflow ID and abort under OOM.
        auto rest = allocator.allocateMultiple(SlotCount{48});
        ASSERT_EQ(allocator.numActiveSlots(), 64);
        releaseSlots(allocator, rest, 0, 32); // releases IDs 16..47 (16..31 low, 32..47 overflow)
        allocator.prepareForShrink(SlotCount{32});
        ASSERT_EQ(allocator.numOverflowSlots(), 16);

        size_t const failuresBefore = gInjectedAllocFailures;
        bool shrinkReleaseThrew = false;
        {
            ScopedFailHostAllocs oom;
            // Release low slot 0 and overflow slot 48, then abort shrink without a single allocation.
            try
            {
                Slot lowSlot;
                lowSlot.setSlot(initial[0]);
                allocator.release(std::move(lowSlot));
                Slot highSlot;
                highSlot.setSlot(rest[32]);
                allocator.release(std::move(highSlot));
                allocator.abortShrink();
            }
            catch (...)
            {
                shrinkReleaseThrew = true;
            }
        }
        EXPECT_FALSE(shrinkReleaseThrew);
        EXPECT_EQ(gInjectedAllocFailures, failuresBefore);
        EXPECT_FALSE(allocator.shrinkInProgress());
        EXPECT_EQ(allocator.numSlots(), 64);
        EXPECT_EQ(allocator.numOverflowSlots(), 0);

        releaseSlots(allocator, initial, 1);
        releaseSlots(allocator, rest, 33);
        EXPECT_EQ(allocator.numOccupiedSlots(), 0);
        EXPECT_EQ(allocator.numFreeSlots(), 64);
        allocator.synchronize();
    }
}

} // namespace
