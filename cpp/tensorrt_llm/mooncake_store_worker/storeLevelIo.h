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

#include "mooncakeClientAbi.h"

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/storeLevelIo.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tensorrt_llm::mooncake_store_worker
{

//! Answers of the store level IO that are not SDK codes.
constexpr int32_t kStoreLevelCallFailed = -100'000;       //!< A store call raised or answered for another key count.
constexpr int32_t kStoreLevelBadArguments = -100'010;     //!< Bad arguments, or a call in the wrong state.
constexpr int32_t kStoreLevelSelfTestMismatch = -100'011; //!< The bring-up self-test read back other bytes.
constexpr int32_t kStoreLevelSlotLost = -100'020;         //!< kDegrade: a get of a slot a failed put marked lost.
constexpr int32_t kStoreLevelBreakerOpen = -100'021;      //!< kDegrade: a put row failed at once, breaker open.

enum class StoreLevelFatalMode : uint8_t
{
    kAbort,  //!< Log the fatal line to stderr, then std::abort().
    kRecord, //!< Tests: record the fatal line and leave the op's done word unwritten.
    //! A failed row (an answer that is not retried, a spent retry budget, a call that raised) degrades instead of
    //! ending the process: a put row's slot is marked lost, a get row's destination is not valid, and the op still
    //! completes, with TLLM_KV_STORE_DONE_FAILED in its done word. A get of a lost slot fails at once, without a store
    //! call, so a lost slot never answers stale bytes; a later successful put of the slot clears the mark. A put
    //! failure opens a breaker: for `breakerS` seconds every put row fails at once (its slot lost) instead of waiting
    //! on a store that just failed. Contract violations at submit() stay fatal (as kAbort).
    kDegrade,
};

struct StoreLevelIoOptions
{
    //! Every key is `<keyStem>/g<pool group>/<slot in lowercase hex>`.
    std::string keyStem;
    //! The segment (a provider's `host:port`) every object prefers: none or one. Empty when striping.
    std::vector<std::string> preferredSegments{};
    //! Opt-in striping: the segments the slot objects spread over (distinct, at most kMaxStripeSegments), and one
    //! positive weight per segment (stripePlacement.h). Each object prefers exactly one of them, chosen per slot at
    //! configure(): one segment per object, because the master tries a preferred list in order and the first segment
    //! with room would take every object. Empty: no striping.
    std::vector<std::string> stripeSegments{};
    std::vector<uint64_t> stripeWeights{};
    int putThreads{3};                //!< Threads that take puts, and a waiting get first.
    int getThreads{2};                //!< Threads that take gets only.
    size_t rowsPerCall{256};          //!< Most rows in one batch_upsert_from or batch_get_into call.
    size_t preallocRowsPerCall{1024}; //!< Most keys in one put session call while preallocating.
    bool preallocate{true};           //!< configure() creates every slot object (put sessions, no data).
    double retryBudgetS{5.0};         //!< How long a call retries its transient rows, from its first answer.
    StoreLevelFatalMode fatalMode{StoreLevelFatalMode::kAbort};
    double breakerS{30.0}; //!< kDegrade: how long put rows fail at once after a put row failed (0: no breaker).
};

//! The IO table of a KVCMv2 store level (storeLevelIo.h) over a Mooncake store client: one store object per
//! store-level slot, hard-pinned and allocated at configure() on the preferred segment (with striping: on the slot's
//! own stripe segment, which every put of the slot names again), rewritten in place by batch_upsert_from (the
//! master's same key, same size upsert reuses the object's buffers) and read by batch_get_into. The one runtime
//! allocation: an upsert that fails its transfer is revoked by the master, which drops the object, so its retry
//! allocates it again (counted as putRowsReallocated). A get answered LEASE_EXPIRED received its bytes and is
//! done: the objects are never removed while the level runs.
//!
//! submit() only copies the op and returns; threads of its own, which never touch Python, run the store
//! calls. A get thread takes gets only; a put thread takes a waiting get before a put. Each op is cut into
//! calls of `rowsPerCall` rows; with striping a put's rows are grouped by segment first, so that each put call
//! names one segment. Rows answered REPLICA_IS_NOT_READY, OBJECT_HAS_REPLICATION_TASK,
//! OBJECT_REPLICA_BUSY, TRANSFER_FAIL or an RPC failure are retried (1 ms backoff doubling to 64 ms) for at
//! most `retryBudgetS`; any other answer, or a spent retry budget, is fatal (StoreLevelFatalMode::kDegrade
//! degrades the row instead). Once every row of an op succeeded (or degraded), its done word is written (release
//! order).
class StoreLevelIo
{
public:
    //! Throws std::invalid_argument for bad options.
    StoreLevelIo(std::shared_ptr<mirror::PyClient> client, StoreLevelIoOptions options);
    ~StoreLevelIo(); //!< close(0) if not closed.

    StoreLevelIo(StoreLevelIo const&) = delete;
    StoreLevelIo& operator=(StoreLevelIo const&) = delete;

    //! The table KVCMv2 calls; valid for the life of this object.
    [[nodiscard]] TllmKvStoreLevelIoV1 const* table() const noexcept;

    int32_t registerMemory(void* base, uint64_t bytes);
    int32_t unregisterMemory(void* base);
    int32_t configure(uint32_t numPoolGroups, uint64_t const* slotBytes, uint64_t const* numSlots);
    void submit(TllmKvStoreOp const* op);
    uint64_t drain(double timeoutS);
    void stats(TllmKvStoreLevelIoStats* out);

    //! Slots a put wrote at least once (preallocation and the self-test do not count), over all pool groups.
    [[nodiscard]] uint64_t slotsWritten() const noexcept;

    //! Answers counted beside the table's stats.
    struct Counters
    {
        uint64_t leaseExpiredGets{0};   //!< Get rows answered LEASE_EXPIRED: the bytes arrived, taken as done.
        uint64_t putRowsReallocated{0}; //!< Put rows retried after TRANSFER_FAIL: the retry allocates again.
        // StoreLevelFatalMode::kDegrade only (zero otherwise).
        uint64_t degradeEvents{0};      //!< Store calls (or breaker skips) that degraded at least one row.
        uint64_t degradedPutOps{0};     //!< Put ops completed with TLLM_KV_STORE_DONE_FAILED.
        uint64_t degradedPutRows{0};    //!< Put rows whose slot was marked lost (breaker skips included).
        uint64_t degradedGetOps{0};     //!< Get ops completed with TLLM_KV_STORE_DONE_FAILED.
        uint64_t degradedGetRows{0};    //!< Get rows that failed (lost-slot gets included).
        uint64_t lostSlotGetRows{0};    //!< Get rows of a lost slot, failed without a store call.
        uint64_t breakerTrips{0};       //!< Times the put breaker opened.
        uint64_t breakerSkippedRows{0}; //!< Put rows failed at once while the breaker was open.
        uint64_t lostSlots{0};          //!< Slots marked lost now.
    };

    [[nodiscard]] Counters counters() const noexcept;

    //! Bring-up costs: the bytes registered now, and the time spent in registerMemory and in configure.
    struct BringUp
    {
        uint64_t registeredBytes{0};
        uint64_t registerMicros{0};
        uint64_t configureMicros{0};
    };

    [[nodiscard]] BringUp bringUp() const noexcept;
    //! (slot bytes, slot count) of each pool group once configured; empty before.
    [[nodiscard]] std::vector<std::pair<uint64_t, uint64_t>> layout() const;

    //! The slots one stripe segment holds over all pool groups, and their bytes.
    struct StripeShare
    {
        std::string segment;
        uint64_t slots{0};
        uint64_t bytes{0};
    };

    //! One share per stripe segment, in stripeSegments order, once configured; empty before and without striping.
    [[nodiscard]] std::vector<StripeShare> stripeLayout() const;
    //! The fatal lines recorded under StoreLevelFatalMode::kRecord.
    [[nodiscard]] std::vector<std::string> fatalRecords() const;
    //! StoreLevelFatalMode::kDegrade: the first kMaxDegradeRecords DEGRADE lines (each one also goes to stderr, rate
    //! limited).
    [[nodiscard]] std::vector<std::string> degradeRecords() const;
    static constexpr size_t kMaxDegradeRecords = 1024;
    //! Whether a failed put marked the slot lost (and no later put rewrote it). False outside the layout.
    [[nodiscard]] bool slotLost(uint32_t poolGroup, uint64_t slot) const;
    //! Removes every slot object of the configured layout (batchRemove, forced, 1024 keys per call; absent keys are
    //! skipped); the count removed, or the first other negative code. Nothing before configure() was called.
    long removeAll();
    //! Drains for up to `timeoutS`, then stops and joins the threads (a running call is waited for); returns
    //! the ops still pending. An op submitted later is fatal (bad state). Idempotent.
    uint64_t close(double timeoutS);

private:
    struct State;
    std::unique_ptr<State> mState;
};

} // namespace tensorrt_llm::mooncake_store_worker
