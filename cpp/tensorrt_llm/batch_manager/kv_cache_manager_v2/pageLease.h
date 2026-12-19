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

#include "kv_cache_manager_v2/blockRadixTree.h"
#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/kvCache.h"
#include "kv_cache_manager_v2/lifeCycleRegistry.h"
#include "kv_cache_manager_v2/page.h"
#include "kv_cache_manager_v2/storageManager.h"
#include "kv_cache_manager_v2/utils/sharedPtr.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

class KvCacheManager;

//! Handle of one page lease. Counted up for the whole process and never reused, also not by
//! another manager.
using PageLeaseId = std::uint64_t;

//! Consecutive whole pages of one KvCache in one cache group.
struct PageRun
{
    CacheGroupId cacheGroup{0};
    BlockOrdinal firstBlock{0};
    std::vector<int> pageIndices;
};

//! Tokens [begin, end) of one cache group (for SSM checkpoints, begin == end == endpoint is also valid).
struct TokenRange
{
    CacheGroupId cacheGroup{0};
    int begin{0};
    int end{0};
};

//! One resident page leased by BlockKey through tryLeaseByResident() (E2/E7).
struct ResidentPageLeaseEntry
{
    BlockKey blockKey{};
    CacheGroupId cacheGroup{0};
    CacheLevel cacheLevel{kHotLevel};
    PoolGroupIndex poolGroupIndex{0};
    SlotId slotId{0};
    int numTokensInBlock = 0;
    int blockTokens = 0;
    bool isCold = false;
    bool isColdShadow = false;
};

//! Coalesced contiguous run of slot IDs in one (cacheLevel, poolGroupIndex) for RDMA scatter/gather.
struct ContiguousSlotSpan
{
    CacheLevel cacheLevel{kHotLevel};
    PoolGroupIndex poolGroupIndex{0};
    SlotId startSlot{0};
    SlotCount count{0};
};

//! Result of a batched BlockKey resident lease query (E2).
struct ResidentLeaseResult
{
    std::optional<PageLeaseId> leaseId;
    uint64_t bootId = 0;
    bool bootIdMismatch = false;
    std::vector<ResidentPageLeaseEntry> entries;
    std::vector<std::pair<size_t, CacheGroupId>> missed;
    std::vector<ContiguousSlotSpan> contiguousSpans;
};

// ---------------------------------------------------------------------------
// PageLeases — the pages of one KvCacheManager that are lent out.
//
// Supports:
//   - Per-request hot leases (lease / giveBack / written / takeContent), including frozen SSM
//     checkpoints and live SSM state (E7), with Sparse flushSparseUnits() and Batch::waitPublished()
//     barrier enforcement.
//   - Request-independent batched BlockKey resident leases (tryLeaseByResident, E2) across hot GPU
//     and cold HOST_MEM levels via ColdPagePin / PinnedColdSlot without promoting cold pages to GPU.
// ---------------------------------------------------------------------------
class PageLeases
{
public:
    explicit PageLeases(KvCacheManager& manager);

    PageLeases(PageLeases const&) = delete;
    PageLeases& operator=(PageLeases const&) = delete;

    //! The name of this cache instance, given on the first call. The cache must be open and belong to this manager.
    [[nodiscard]] CacheInstanceId nameOf(KvCache& cache);

    //! Retire the name of a cache instance; existing leases stay out until given back.
    void retire(CacheInstanceId cache);

    //! Lease every page of `runs`, all or none.
    [[nodiscard]] std::optional<PageLeaseId> lease(
        CacheInstanceId cache, std::vector<PageRun> const& runs, bool exclusive);

    //! E2/E7: Batch-lease resident committed pages directly by 256-bit BlockKey in a single API-lock
    //! acquisition. Hot pages take a share of UniqPageLock; HOST_MEM cold pages take a shared
    //! ColdPagePin in place without promoting to GPU. When `preferColdShadow` is true, GPU pages that
    //! retain an immutable HOST_MEM shadow copy (E4) are lent from HOST_MEM with zero GPU interference.
    //! Pages whose sparse units have not yet been flushed via Batch::flushSparseUnits() are skipped.
    [[nodiscard]] ResidentLeaseResult tryLeaseByResident(uint64_t expectedBootId,
        std::vector<BlockKey> const& blockKeys, std::vector<CacheGroupId> const& groups, bool allowColdLevel = true,
        bool preferColdShadow = false);

    //! Return leases. May be called on a thread without the manager's CUDA context.
    std::vector<bool> giveBack(std::vector<PageLeaseId> const& leases);

    //! For each handle, whether that lease is out.
    [[nodiscard]] std::vector<bool> areOut(std::vector<PageLeaseId> const& leases) const;

    //! How many leases are out.
    [[nodiscard]] std::size_t count() const;

    //! Whether a lease is out on pages leased from `cache`.
    [[nodiscard]] bool lentFrom(KvCache const& cache) const;

    //! Tokens `cache` has written that a shared lease would currently grant on `runs`.
    [[nodiscard]] std::vector<TokenRange> written(CacheInstanceId cache, std::vector<PageRun> const& runs) const;

    //! Take what a writer wrote under an exclusive lease as content of the lease's cache at `position`.
    std::optional<bool> takeContent(
        PageLeaseId lease, int position, std::vector<TokenRange> const& arrived, bool reusable);

private:
    friend class KvCacheManager;

    struct Lease
    {
        KvCache* cache = nullptr;
        bool exclusive = false;
        std::vector<SharedPtr<UniqPageLock>> locks;
        std::vector<SharedPtr<ColdSlotPin>> coldPins;
    };

    [[nodiscard]] bool anyOut() const noexcept
    {
        return !mLeases.empty();
    }

    [[nodiscard]] std::size_t numOut() const noexcept
    {
        return mLeases.size();
    }

    void cacheClosed(KvCache& cache) noexcept;
    void leakAll() noexcept;

    [[nodiscard]] KvCache* find(CacheInstanceId cache) const noexcept;
    void checkRun(PageRun const& run) const;
    [[nodiscard]] static BlockPage const* entryOf(KvCache const& cache, PageRun const& run, std::size_t index);
    [[nodiscard]] static Page* mappedPage(BlockPage const& entry, int pageIndex);
    [[nodiscard]] bool hasLease(KvCache const& cache, bool exclusive) const noexcept;
    [[nodiscard]] bool admits(KvCache const& cache, bool exclusive) const noexcept;
    [[nodiscard]] static Page* leasablePage(
        KvCache const& cache, PageRun const& run, std::size_t index, bool exclusive);
    [[nodiscard]] static bool bringsAllBelow(
        KvCache const& cache, Lease const& lease, int position, std::vector<TokenRange> const& arrived);

    KvCacheManager& mManager;
    std::map<PageLeaseId, Lease> mLeases;
    std::unordered_map<CacheInstanceId, KvCache*> mNamedCaches;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
