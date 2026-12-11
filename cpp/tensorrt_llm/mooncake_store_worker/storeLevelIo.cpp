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

#include "storeLevelIo.h"

#include "stripePlacement.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tensorrt_llm::mooncake_store_worker
{
namespace
{

using Clock = std::chrono::steady_clock;

//! KVCMv2 cuts its rows into ops of at most this many.
constexpr uint32_t kMaxRowsPerOp = 4096;
// A longer wait (inf included) is cut to this: the clock's integer ticks cannot hold it.
constexpr double kLongestWaitS = 24 * 3600.0;
constexpr auto kFirstBackoff = std::chrono::milliseconds(1);
constexpr auto kLongestBackoff = std::chrono::milliseconds(64);
constexpr size_t kScratchAlignment = 4096;

Clock::duration durationOf(double seconds)
{
    double const bounded = std::clamp(std::isnan(seconds) ? 0.0 : seconds, 0.0, kLongestWaitS);
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(bounded));
}

//! The answers a call retries: the object or the path to it is busy for a moment.
bool isTransient(int64_t code)
{
    switch (code)
    {
    case mirror::kReplicaIsNotReady:
    case mirror::kObjectHasReplicationTask:
    case mirror::kObjectReplicaBusy:
    case mirror::kTransferFail:
    case mirror::kRpcFail:
    case mirror::kRpcTimeout: return true;
    default: return false;
    }
}

//! Store call latencies in buckets a quarter octave wide: bucket b holds (2^((b-1)/4), 2^(b/4)] µs, bucket 0
//! at most 1 µs, the last one everything longer. A percentile answers its bucket's upper bound.
class LatencyHistogram
{
public:
    void add(uint64_t micros) noexcept
    {
        mCounts[bucketOf(micros)].fetch_add(1, std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t percentile(double fraction) const noexcept
    {
        std::array<uint64_t, kBuckets> counts{};
        uint64_t total = 0;
        for (size_t b = 0; b < kBuckets; ++b)
        {
            counts[b] = mCounts[b].load(std::memory_order_relaxed);
            total += counts[b];
        }
        if (total == 0)
        {
            return 0;
        }
        auto const target = static_cast<uint64_t>(std::ceil(fraction * static_cast<double>(total)));
        uint64_t seen = 0;
        for (size_t b = 0; b < kBuckets; ++b)
        {
            seen += counts[b];
            if (seen >= std::max<uint64_t>(target, 1))
            {
                return upperBound(b);
            }
        }
        return upperBound(kBuckets - 1);
    }

private:
    static constexpr size_t kBuckets = 128;

    static size_t bucketOf(uint64_t micros) noexcept
    {
        if (micros <= 1)
        {
            return 0;
        }
        auto const bucket = static_cast<size_t>(std::ceil(4.0 * std::log2(static_cast<double>(micros))));
        return std::min(bucket, kBuckets - 1);
    }

    static uint64_t upperBound(size_t bucket) noexcept
    {
        return static_cast<uint64_t>(std::floor(std::exp2(static_cast<double>(bucket) / 4.0)));
    }

    std::array<std::atomic<uint64_t>, kBuckets> mCounts{};
};

//! One op of KVCMv2: its rows, copied at submission. The calls of an op handle disjoint rows.
struct Op
{
    uint64_t seq{0};
    uint32_t kind{0};
    std::vector<TllmKvStoreRow> rows;
    uint32_t* doneWord{nullptr};
    uint32_t doneValue{0};
    std::atomic<size_t> callsLeft{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> degraded{false}; //!< kDegrade: a row failed; the done word carries TLLM_KV_STORE_DONE_FAILED.
};

//! kDegrade: how many DEGRADE lines go to stderr before the rate limit, and the limit's period.
constexpr uint64_t kDegradeLinesBeforeLimit = 16;
constexpr auto kDegradeLinePeriod = std::chrono::seconds(1);

//! Rows [begin, end) of an op: one store call, with its retries.
struct Call
{
    std::shared_ptr<Op> op;
    size_t begin{0};
    size_t end{0};
    //! A striped put's segment index (all its rows share it); -1 for a get or without striping.
    int32_t segment{-1};
};

std::string_view kindName(uint32_t kind)
{
    return kind == TLLM_KV_STORE_OP_PUT ? "put" : kind == TLLM_KV_STORE_OP_GET ? "get" : "unknown";
}

} // namespace

struct StoreLevelIo::State
{
    std::shared_ptr<mirror::PyClient> client;
    StoreLevelIoOptions options;
    mirror::ReplicateConfig putConfig;
    //! With striping: putConfig preferring stripe segment i alone, for each i. Empty without striping.
    std::vector<mirror::ReplicateConfig> stripeConfigs;
    TllmKvStoreLevelIoV1 table{};

    // The layout: written once by configure(), before `configured` is released.
    std::vector<uint64_t> slotBytes;
    std::vector<uint64_t> numSlots;
    //! With striping: the stripe segment index of every slot, per pool group (stripePlacement), and the shares.
    std::vector<std::vector<uint8_t>> placement;
    std::vector<StoreLevelIo::StripeShare> stripeShares;
    std::atomic<bool> configured{false};
    std::atomic<bool> configuring{false};

    std::mutex registryMutex;
    std::unordered_map<void*, uint64_t> registered;
    std::atomic<uint64_t> registeredBytes{0};
    std::atomic<uint64_t> registerMicros{0};
    std::atomic<uint64_t> configureMicros{0};

    std::mutex mutex;
    std::condition_variable work;
    std::condition_variable idle;
    std::deque<Call> puts;
    std::deque<Call> gets;
    size_t running{0};
    bool stopping{false};
    bool closed{false};
    uint64_t pendingAtClose{0};
    std::vector<std::thread> threads;

    std::atomic<uint64_t> queuedOps{0};
    std::atomic<uint64_t> maxQueuedOps{0};
    std::atomic<uint64_t> putOps{0};
    std::atomic<uint64_t> putRows{0};
    std::atomic<uint64_t> putBytes{0};
    std::atomic<uint64_t> getOps{0};
    std::atomic<uint64_t> getRows{0};
    std::atomic<uint64_t> getBytes{0};
    std::atomic<uint64_t> retries{0};
    std::atomic<uint64_t> leaseExpiredGets{0};
    std::atomic<uint64_t> putRowsReallocated{0};
    LatencyHistogram putLatency;
    LatencyHistogram getLatency;

    // One bit per slot: written by a put at least once.
    std::vector<std::unique_ptr<std::atomic<uint64_t>[]>> writtenBits;
    std::atomic<uint64_t> slotsWritten{0};

    mutable std::mutex fatalMutex;
    std::vector<std::string> fatalRecords;

    // kDegrade: one bit per slot, set by a failed put of the slot and cleared by a successful one.
    std::vector<std::unique_ptr<std::atomic<uint64_t>[]>> lostBits;
    std::atomic<uint64_t> lostSlots{0};
    // kDegrade: the put breaker is open until this steady-clock tick count.
    std::atomic<Clock::rep> breakerUntil{0};
    std::atomic<uint64_t> degradeEvents{0};
    std::atomic<uint64_t> degradedPutOps{0};
    std::atomic<uint64_t> degradedPutRows{0};
    std::atomic<uint64_t> degradedGetOps{0};
    std::atomic<uint64_t> degradedGetRows{0};
    std::atomic<uint64_t> lostSlotGetRows{0};
    std::atomic<uint64_t> breakerTrips{0};
    std::atomic<uint64_t> breakerSkippedRows{0};
    mutable std::mutex degradeMutex;
    std::vector<std::string> degradeRecords;
    uint64_t degradeLinesPrinted{0};
    uint64_t degradeLinesSuppressed{0};
    Clock::time_point lastDegradeLine{};

    [[nodiscard]] bool degradeMode() const noexcept
    {
        return options.fatalMode == StoreLevelFatalMode::kDegrade;
    }

    [[nodiscard]] bool isLost(TllmKvStoreRow const& row) const noexcept
    {
        uint64_t const bit = uint64_t{1} << (row.slot % 64);
        return (lostBits[row.poolGroup][row.slot / 64].load(std::memory_order_acquire) & bit) != 0;
    }

    void setLost(TllmKvStoreRow const& row, bool lost) noexcept
    {
        uint64_t const bit = uint64_t{1} << (row.slot % 64);
        std::atomic<uint64_t>& word = lostBits[row.poolGroup][row.slot / 64];
        if (lost)
        {
            if ((word.fetch_or(bit, std::memory_order_acq_rel) & bit) == 0)
            {
                lostSlots.fetch_add(1, std::memory_order_relaxed);
            }
        }
        else if ((word.load(std::memory_order_relaxed) & bit) != 0
            && (word.fetch_and(~bit, std::memory_order_acq_rel) & bit) != 0)
        {
            lostSlots.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    [[nodiscard]] bool breakerOpen(Clock::time_point now) const noexcept
    {
        return now.time_since_epoch().count() < breakerUntil.load(std::memory_order_acquire);
    }

    void tripBreaker(Clock::time_point now) noexcept
    {
        if (!(options.breakerS > 0.0))
        {
            return;
        }
        Clock::rep const until = (now + durationOf(options.breakerS)).time_since_epoch().count();
        Clock::rep before = breakerUntil.load(std::memory_order_acquire);
        bool const wasOpen = now.time_since_epoch().count() < before;
        while (before < until && !breakerUntil.compare_exchange_weak(before, until, std::memory_order_acq_rel))
        {
        }
        if (!wasOpen)
        {
            breakerTrips.fetch_add(1, std::memory_order_relaxed);
        }
    }

    //! kDegrade: rows `indices` of `op` failed. A put row's slot is marked lost (a get of it then fails at once) and a
    //! put failure opens the breaker; the op completes with TLLM_KV_STORE_DONE_FAILED. One DEGRADE line per event.
    void degrade(Op& op, std::vector<size_t> const& indices, int64_t code, std::string_view call, uint64_t retried,
        std::string_view detail)
    {
        if (indices.empty())
        {
            return;
        }
        bool const isPut = op.kind == TLLM_KV_STORE_OP_PUT;
        if (isPut)
        {
            for (size_t const index : indices)
            {
                setLost(op.rows[index], true);
            }
            tripBreaker(Clock::now());
        }
        op.degraded.store(true, std::memory_order_relaxed);
        degradeEvents.fetch_add(1, std::memory_order_relaxed);
        (isPut ? degradedPutRows : degradedGetRows).fetch_add(indices.size(), std::memory_order_relaxed);

        TllmKvStoreRow const& first = op.rows[indices.front()];
        std::string line = "[store_level] DEGRADE op=" + std::to_string(op.seq) + " kind=";
        line += kindName(op.kind);
        line += " key=";
        line += keyOf(first.poolGroup, first.slot);
        line += " rows=" + std::to_string(indices.size()) + " code=" + std::to_string(code) + " call=";
        line += call;
        line += " after " + std::to_string(retried) + " retries";
        if (!detail.empty())
        {
            line += " (";
            line += detail;
            line += ")";
        }
        line += isPut ? ": slots lost, the pages are never read back" : ": the bytes the get read are not valid";

        auto const now = Clock::now();
        std::lock_guard<std::mutex> lock(degradeMutex);
        if (degradeRecords.size() < kMaxDegradeRecords)
        {
            degradeRecords.push_back(line);
        }
        if (degradeLinesPrinted < kDegradeLinesBeforeLimit || now - lastDegradeLine >= kDegradeLinePeriod)
        {
            if (degradeLinesSuppressed != 0)
            {
                line += " [+" + std::to_string(degradeLinesSuppressed) + " DEGRADE lines suppressed]";
                degradeLinesSuppressed = 0;
            }
            std::fprintf(stderr, "%s\n", line.c_str());
            std::fflush(stderr);
            ++degradeLinesPrinted;
            lastDegradeLine = now;
        }
        else
        {
            ++degradeLinesSuppressed;
        }
    }

    [[nodiscard]] bool striped() const noexcept
    {
        return !stripeConfigs.empty();
    }

    //! The stripe segment index of a slot of the configured layout; -1 without striping.
    [[nodiscard]] int32_t segmentOf(uint32_t poolGroup, uint64_t slot) const noexcept
    {
        return striped() ? static_cast<int32_t>(placement[poolGroup][slot]) : -1;
    }

    //! The replicate config of a put on stripe segment `segment`, or the plain one for -1.
    [[nodiscard]] mirror::ReplicateConfig const& configOf(int32_t segment) const noexcept
    {
        return segment < 0 ? putConfig : stripeConfigs[static_cast<size_t>(segment)];
    }

    [[nodiscard]] std::string keyOf(uint32_t poolGroup, uint64_t slot) const
    {
        char suffix[48];
        int const length = std::snprintf(suffix, sizeof(suffix), "/g%u/%llx", static_cast<unsigned>(poolGroup),
            static_cast<unsigned long long>(slot));
        std::string key = options.keyStem;
        key.append(suffix, static_cast<size_t>(length));
        return key;
    }

    void markWritten(TllmKvStoreRow const& row)
    {
        uint64_t const bit = uint64_t{1} << (row.slot % 64);
        uint64_t const before = writtenBits[row.poolGroup][row.slot / 64].fetch_or(bit, std::memory_order_relaxed);
        if ((before & bit) == 0)
        {
            slotsWritten.fetch_add(1, std::memory_order_relaxed);
        }
    }

    //! The fail-hard path: under kAbort (and kDegrade) one line to stderr and abort(); under kRecord the line is
    //! kept and the op (if any) never writes its done word.
    void fatal(Op* op, uint64_t seq, uint32_t kind, std::string_view key, int64_t code, std::string_view call,
        uint64_t retried, std::string_view detail = {})
    {
        char head[160];
        std::snprintf(head, sizeof(head),
            "[store_level] FATAL op=%llu kind=%.*s key=", static_cast<unsigned long long>(seq),
            static_cast<int>(kindName(kind).size()), kindName(kind).data());
        std::string line = head;
        line += key;
        char tail[160];
        std::snprintf(tail, sizeof(tail), " code=%lld call=%.*s after %llu retries", static_cast<long long>(code),
            static_cast<int>(call.size()), call.data(), static_cast<unsigned long long>(retried));
        line += tail;
        if (!detail.empty())
        {
            line += " (";
            line += detail;
            line += ")";
        }
        if (op != nullptr)
        {
            op->failed.store(true, std::memory_order_relaxed);
        }
        // kDegrade reaches here only for contract violations, which end the process as under kAbort.
        if (options.fatalMode != StoreLevelFatalMode::kRecord)
        {
            std::fprintf(stderr, "%s\n", line.c_str());
            std::fflush(stderr);
            std::abort();
        }
        std::lock_guard<std::mutex> lock(fatalMutex);
        fatalRecords.push_back(std::move(line));
    }

    void runThread(bool takesPuts)
    {
        std::unique_lock<std::mutex> lock(mutex);
        while (true)
        {
            work.wait(lock, [&] { return stopping || !gets.empty() || (takesPuts && !puts.empty()); });
            if (stopping)
            {
                return;
            }
            std::deque<Call>& queue = gets.empty() ? puts : gets;
            Call call = std::move(queue.front());
            queue.pop_front();
            ++running;
            lock.unlock();
            runCall(call);
            lock.lock();
            --running;
            if (call.op->callsLeft.fetch_sub(1, std::memory_order_acq_rel) == 1)
            {
                finish(*call.op);
            }
            idle.notify_all();
        }
    }

    void finish(Op& op)
    {
        if (!op.failed.load(std::memory_order_relaxed))
        {
            bool const isPut = op.kind == TLLM_KV_STORE_OP_PUT;
            bool const degraded = op.degraded.load(std::memory_order_relaxed);
            if (degraded)
            {
                (isPut ? degradedPutOps : degradedGetOps).fetch_add(1, std::memory_order_relaxed);
            }
            else
            {
                (isPut ? putOps : getOps).fetch_add(1, std::memory_order_relaxed);
            }
            uint32_t const value = degraded ? (op.doneValue | TLLM_KV_STORE_DONE_FAILED) : op.doneValue;
            std::atomic_ref<uint32_t>(*op.doneWord).store(value, std::memory_order_release);
        }
        queuedOps.fetch_sub(1, std::memory_order_relaxed);
    }

    //! One store call over the call's rows, then retries of the rows with a transient answer.
    void runCall(Call const& call)
    {
        Op& op = *call.op;
        bool const isPut = op.kind == TLLM_KV_STORE_OP_PUT;
        std::string_view const callName = isPut ? "batch_upsert_from" : "batch_get_into";
        bool const degradeRows = degradeMode();
        std::vector<size_t> pending;
        pending.reserve(call.end - call.begin);
        std::vector<size_t> failedNow;
        for (size_t index = call.begin; index < call.end; ++index)
        {
            // kDegrade: a lost slot holds no valid bytes (the failed upsert was revoked, or left the object's earlier
            // bytes), so its get fails here without a store call.
            (degradeRows && !isPut && isLost(op.rows[index]) ? failedNow : pending).push_back(index);
        }
        if (!failedNow.empty())
        {
            lostSlotGetRows.fetch_add(failedNow.size(), std::memory_order_relaxed);
            degrade(op, failedNow, kStoreLevelSlotLost, callName, 0, "slot lost by a failed put");
            failedNow.clear();
        }
        if (degradeRows && isPut && !pending.empty() && breakerOpen(Clock::now()))
        {
            breakerSkippedRows.fetch_add(pending.size(), std::memory_order_relaxed);
            degrade(op, pending, kStoreLevelBreakerOpen, callName, 0, "put breaker open");
            return;
        }
        if (pending.empty())
        {
            return;
        }
        // The retry budget starts at the first answer: a call that took long by itself still gets its retries.
        std::optional<Clock::time_point> deadline;
        auto backoff = std::chrono::duration_cast<Clock::duration>(kFirstBackoff);
        uint64_t retried = 0;
        while (true)
        {
            mirror::Keys keys;
            std::vector<void*> buffers;
            std::vector<size_t> sizes;
            keys.reserve(pending.size());
            buffers.reserve(pending.size());
            sizes.reserve(pending.size());
            for (size_t const index : pending)
            {
                TllmKvStoreRow const& row = op.rows[index];
                keys.push_back(keyOf(row.poolGroup, row.slot));
                buffers.push_back(reinterpret_cast<void*>(static_cast<uintptr_t>(row.address)));
                sizes.push_back(static_cast<size_t>(slotBytes[row.poolGroup]));
            }
            std::vector<int64_t> answers;
            std::string error;
            auto const start = Clock::now();
            try
            {
                if (isPut)
                {
                    auto const codes = client->batch_upsert_from(keys, buffers, sizes, configOf(call.segment));
                    answers.assign(codes.begin(), codes.end());
                }
                else
                {
                    answers = client->batch_get_into(keys, buffers, sizes);
                }
            }
            catch (std::exception const& raised)
            {
                error = raised.what();
            }
            auto const answered = Clock::now();
            if (!deadline.has_value())
            {
                deadline = answered + durationOf(options.retryBudgetS);
            }
            auto const micros = std::chrono::duration_cast<std::chrono::microseconds>(answered - start).count();
            (isPut ? putLatency : getLatency).add(static_cast<uint64_t>(std::max<int64_t>(micros, 0)));
            if (error.empty() && answers.size() != keys.size())
            {
                error = "answered " + std::to_string(answers.size()) + " codes for " + std::to_string(keys.size())
                    + " keys";
            }
            if (!error.empty())
            {
                if (degradeRows)
                {
                    degrade(op, pending, kStoreLevelCallFailed, callName, retried, error);
                    return;
                }
                fatal(&op, op.seq, op.kind, keys.front(), kStoreLevelCallFailed, callName, retried, error);
                return;
            }
            std::vector<size_t> again;
            int64_t againCode = 0;
            int64_t failedCode = 0;
            uint64_t doneRows = 0;
            uint64_t doneBytes = 0;
            for (size_t i = 0; i < keys.size(); ++i)
            {
                int64_t const answer = answers[i];
                bool ok = isPut ? answer == mirror::kOk : answer == static_cast<int64_t>(sizes[i]);
                if (!isPut && answer == mirror::kLeaseExpired)
                {
                    // The bytes arrived; only the read lease ran out before the transfer finished. A slot object is
                    // hard-pinned and never removed while this process runs, and KVCMv2 puts no new bytes into the
                    // slot before this get completed, so the lease protects nothing here.
                    ok = true;
                    leaseExpiredGets.fetch_add(1, std::memory_order_relaxed);
                }
                if (ok)
                {
                    ++doneRows;
                    doneBytes += sizes[i];
                    if (isPut)
                    {
                        markWritten(op.rows[pending[i]]);
                        if (degradeRows)
                        {
                            setLost(op.rows[pending[i]], false);
                        }
                    }
                    continue;
                }
                if (!isTransient(answer))
                {
                    if (degradeRows)
                    {
                        // The other rows of the call still count: only this row degrades.
                        if (failedNow.empty())
                        {
                            failedCode = answer;
                        }
                        failedNow.push_back(pending[i]);
                        continue;
                    }
                    fatal(&op, op.seq, op.kind, keys[i], answer, callName, retried,
                        answer > 0 ? "read another size than the slot's" : std::string_view{});
                    return;
                }
                if (again.empty())
                {
                    againCode = answer;
                }
                if (isPut && answer == mirror::kTransferFail)
                {
                    // The master revoked the failed upsert, which dropped the object: the retry allocates it again.
                    putRowsReallocated.fetch_add(1, std::memory_order_relaxed);
                }
                again.push_back(pending[i]);
            }
            (isPut ? putRows : getRows).fetch_add(doneRows, std::memory_order_relaxed);
            (isPut ? putBytes : getBytes).fetch_add(doneBytes, std::memory_order_relaxed);
            if (!failedNow.empty())
            {
                degrade(op, failedNow, failedCode, callName, retried,
                    failedCode > 0 ? "read another size than the slot's" : "answer not retried");
                failedNow.clear();
            }
            if (again.empty())
            {
                return;
            }
            if (Clock::now() + backoff > *deadline)
            {
                if (degradeRows)
                {
                    degrade(op, again, againCode, callName, retried, "retry budget spent");
                    return;
                }
                fatal(&op, op.seq, op.kind, keyOf(op.rows[again.front()].poolGroup, op.rows[again.front()].slot),
                    againCode, callName, retried, "retry budget spent");
                return;
            }
            if (degradeRows && isPut && breakerOpen(Clock::now()))
            {
                // Another call's put just failed: stop retrying against the same store.
                breakerSkippedRows.fetch_add(again.size(), std::memory_order_relaxed);
                degrade(op, again, againCode, callName, retried, "put breaker open");
                return;
            }
            std::this_thread::sleep_for(backoff);
            backoff = std::min(backoff * 2, std::chrono::duration_cast<Clock::duration>(kLongestBackoff));
            ++retried;
            retries.fetch_add(1, std::memory_order_relaxed);
            pending = std::move(again);
        }
    }

    //! Starts and ends put sessions for `keys` of `bytes` each under `config`: 0, or the first refusal (the sessions
    //! that did start are revoked then).
    int32_t startAndEndSessions(mirror::Keys const& keys, size_t bytes, mirror::ReplicateConfig const& config)
    {
        std::vector<size_t> const sizes(keys.size(), bytes);
        std::vector<int> started;
        try
        {
            started = client->batch_put_session_start(keys, sizes, config);
        }
        catch (std::exception const&)
        {
            return kStoreLevelCallFailed;
        }
        if (started.size() != keys.size())
        {
            return kStoreLevelCallFailed;
        }
        auto const refused = std::find_if(started.begin(), started.end(), [](int c) { return c != 0; });
        if (refused != started.end())
        {
            mirror::Keys open;
            for (size_t i = 0; i < keys.size(); ++i)
            {
                if (started[i] == mirror::kOk)
                {
                    open.push_back(keys[i]);
                }
            }
            if (!open.empty())
            {
                try
                {
                    client->batch_put_session_revoke(open);
                }
                catch (std::exception const&)
                {
                    // The bring-up fails with the start's code either way.
                }
            }
            return *refused;
        }
        std::vector<int> ended;
        try
        {
            ended = client->batch_put_session_end(keys);
        }
        catch (std::exception const&)
        {
            return kStoreLevelCallFailed;
        }
        if (ended.size() != keys.size())
        {
            return kStoreLevelCallFailed;
        }
        for (int const code : ended)
        {
            if (code != mirror::kOk)
            {
                return code;
            }
        }
        return 0;
    }

    //! Every slot object, allocated by put sessions without data: runtime upserts then reuse their buffers. With
    //! striping, each session call names one segment: the pool group's slots of each segment in turn.
    int32_t preallocate()
    {
        // Without striping every slot has segment -1: one pass over the slots.
        int32_t const firstSegment = striped() ? 0 : -1;
        int32_t const endSegment = striped() ? static_cast<int32_t>(stripeConfigs.size()) : 0;
        mirror::Keys keys;
        for (uint32_t pg = 0; pg < slotBytes.size(); ++pg)
        {
            auto const bytes = static_cast<size_t>(slotBytes[pg]);
            for (int32_t segment = firstSegment; segment < endSegment; ++segment)
            {
                keys.clear();
                for (uint64_t slot = 0; slot <= numSlots[pg]; ++slot)
                {
                    bool const end = slot == numSlots[pg];
                    if (!end && segmentOf(pg, slot) == segment)
                    {
                        keys.push_back(keyOf(pg, slot));
                    }
                    if (!keys.empty() && (end || keys.size() == options.preallocRowsPerCall))
                    {
                        if (int32_t const code = startAndEndSessions(keys, bytes, configOf(segment)); code != 0)
                        {
                            return code;
                        }
                        keys.clear();
                    }
                }
            }
        }
        return 0;
    }

    //! The slots the self-test writes in pool group `pg`: slot 0 without striping, else the first slot of each stripe
    //! segment that holds one, so that every segment is written and read once.
    [[nodiscard]] std::vector<uint64_t> selfTestSlots(uint32_t pg) const
    {
        std::vector<uint64_t> slots;
        if (numSlots[pg] == 0)
        {
            return slots;
        }
        if (!striped())
        {
            slots.push_back(0);
            return slots;
        }
        std::vector<bool> seen(stripeConfigs.size(), false);
        for (uint64_t slot = 0; slot < numSlots[pg] && slots.size() < stripeConfigs.size(); ++slot)
        {
            if (!seen[placement[pg][slot]])
            {
                seen[placement[pg][slot]] = true;
                slots.push_back(slot);
            }
        }
        return slots;
    }

    //! Writes a pattern into the self-test slots of each pool group (selfTestSlots) and reads it back, through a
    //! scratch buffer it registers itself.
    int32_t selfTest()
    {
        for (uint32_t pg = 0; pg < slotBytes.size(); ++pg)
        {
            if (numSlots[pg] == 0)
            {
                continue;
            }
            size_t const bytes = static_cast<size_t>(slotBytes[pg]);
            size_t const scratchBytes = (2 * bytes + kScratchAlignment - 1) / kScratchAlignment * kScratchAlignment;
            std::unique_ptr<uint8_t, decltype(&std::free)> scratch(
                static_cast<uint8_t*>(std::aligned_alloc(kScratchAlignment, scratchBytes)), &std::free);
            if (!scratch)
            {
                return kStoreLevelBadArguments;
            }
            uint8_t* pattern = scratch.get();
            uint8_t* readBack = pattern + bytes;
            for (size_t i = 0; i < bytes; ++i)
            {
                pattern[i] = static_cast<uint8_t>((i * 131 + pg * 7 + 1) & 0xff);
            }
            int32_t code = 0;
            try
            {
                code = client->register_buffer(scratch.get(), scratchBytes);
            }
            catch (std::exception const&)
            {
                code = kStoreLevelCallFailed;
            }
            if (code != 0)
            {
                return code;
            }
            for (uint64_t const slot : selfTestSlots(pg))
            {
                if (code != 0)
                {
                    break;
                }
                std::memset(readBack, 0, bytes);
                mirror::Keys const keys{keyOf(pg, slot)};
                try
                {
                    auto const put = client->batch_upsert_from(keys, {pattern}, {bytes}, configOf(segmentOf(pg, slot)));
                    code = put.size() != 1 ? kStoreLevelCallFailed : put[0];
                    if (code == 0)
                    {
                        auto const got = client->batch_get_into(keys, {readBack}, {bytes});
                        code = got.size() != 1 ? kStoreLevelCallFailed
                            : got[0] < 0       ? static_cast<int32_t>(got[0])
                            : got[0] != static_cast<int64_t>(bytes) || std::memcmp(pattern, readBack, bytes) != 0
                            ? kStoreLevelSelfTestMismatch
                            : 0;
                    }
                }
                catch (std::exception const&)
                {
                    code = kStoreLevelCallFailed;
                }
            }
            int32_t unregistered = 0;
            try
            {
                unregistered = client->unregister_buffer(scratch.get());
            }
            catch (std::exception const&)
            {
                unregistered = kStoreLevelCallFailed;
            }
            if (code != 0)
            {
                return code;
            }
            if (unregistered != 0)
            {
                return unregistered;
            }
        }
        return 0;
    }
};

namespace
{

StoreLevelIo* ioOf(void* ctx)
{
    return static_cast<StoreLevelIo*>(ctx);
}

int32_t registerMemoryEntry(void* ctx, void* base, uint64_t bytes)
{
    return ioOf(ctx)->registerMemory(base, bytes);
}

int32_t unregisterMemoryEntry(void* ctx, void* base)
{
    return ioOf(ctx)->unregisterMemory(base);
}

int32_t configureEntry(void* ctx, uint32_t numPoolGroups, uint64_t const* slotBytes, uint64_t const* numSlots)
{
    return ioOf(ctx)->configure(numPoolGroups, slotBytes, numSlots);
}

void submitEntry(void* ctx, TllmKvStoreOp const* op)
{
    ioOf(ctx)->submit(op);
}

uint64_t drainEntry(void* ctx, double timeoutS)
{
    return ioOf(ctx)->drain(timeoutS);
}

void statsEntry(void* ctx, TllmKvStoreLevelIoStats* out)
{
    ioOf(ctx)->stats(out);
}

} // namespace

StoreLevelIo::StoreLevelIo(std::shared_ptr<mirror::PyClient> client, StoreLevelIoOptions options)
    : mState(std::make_unique<State>())
{
    if (!client)
    {
        throw std::invalid_argument("the store level IO needs a store client");
    }
    if (options.keyStem.empty() || options.keyStem.back() == '/')
    {
        throw std::invalid_argument("the key stem must be non-empty and not end with '/'");
    }
    if (options.preferredSegments.size() > 1
        || std::any_of(options.preferredSegments.begin(), options.preferredSegments.end(),
            [](std::string const& segment) { return segment.empty(); }))
    {
        throw std::invalid_argument("at most one preferred segment, and a non-empty one");
    }
    if (!options.stripeSegments.empty() || !options.stripeWeights.empty())
    {
        if (!options.preferredSegments.empty())
        {
            throw std::invalid_argument("striping and a preferred segment exclude each other");
        }
        if (options.stripeWeights.size() != options.stripeSegments.size())
        {
            throw std::invalid_argument("one stripe weight per stripe segment");
        }
        checkStripeWeights(options.stripeWeights);
        std::unordered_set<std::string> seen;
        for (std::string const& segment : options.stripeSegments)
        {
            if (segment.empty() || !seen.insert(segment).second)
            {
                throw std::invalid_argument("stripe segments must be non-empty and distinct");
            }
        }
    }
    if (options.putThreads < 1 || options.getThreads < 0)
    {
        throw std::invalid_argument("put_threads must be at least 1 and get_threads at least 0");
    }
    if (options.rowsPerCall < 1 || options.preallocRowsPerCall < 1)
    {
        throw std::invalid_argument("rows_per_call and prealloc_rows_per_call must be at least 1");
    }
    if (!(options.retryBudgetS >= 0.0))
    {
        throw std::invalid_argument("retry_budget_s must be a number of seconds, at least 0");
    }
    if (!(options.breakerS >= 0.0))
    {
        throw std::invalid_argument("breaker_s must be a number of seconds, at least 0");
    }
    State& state = *mState;
    state.client = std::move(client);
    state.options = std::move(options);
    // One hard-pinned replica: never evicted, and an upsert of the same size reuses its buffers.
    state.putConfig.replicaNum = 1;
    state.putConfig.withHardPin = true;
    state.putConfig.preferredSegments = state.options.preferredSegments;
    state.putConfig.preferAllocInSameNode = false; // batch_upsert_from refuses it
    for (std::string const& segment : state.options.stripeSegments)
    {
        mirror::ReplicateConfig& config = state.stripeConfigs.emplace_back(state.putConfig);
        config.preferredSegments = {segment};
    }
    state.table.abiVersion = TLLM_KV_STORE_LEVEL_IO_ABI_VERSION;
    state.table.structBytes = sizeof(TllmKvStoreLevelIoV1);
    state.table.maxRowsPerOp = kMaxRowsPerOp;
    state.table.ctx = this;
    state.table.registerMemory = &registerMemoryEntry;
    state.table.unregisterMemory = &unregisterMemoryEntry;
    state.table.configure = &configureEntry;
    state.table.submit = &submitEntry;
    state.table.drain = &drainEntry;
    state.table.stats = &statsEntry;
    for (int i = 0; i < state.options.putThreads; ++i)
    {
        state.threads.emplace_back([&state] { state.runThread(/*takesPuts=*/true); });
    }
    for (int i = 0; i < state.options.getThreads; ++i)
    {
        state.threads.emplace_back([&state] { state.runThread(/*takesPuts=*/false); });
    }
}

StoreLevelIo::~StoreLevelIo()
{
    close(0.0);
}

TllmKvStoreLevelIoV1 const* StoreLevelIo::table() const noexcept
{
    return &mState->table;
}

int32_t StoreLevelIo::registerMemory(void* base, uint64_t bytes)
{
    State& state = *mState;
    if (base == nullptr || bytes == 0)
    {
        return kStoreLevelBadArguments;
    }
    std::lock_guard<std::mutex> lock(state.registryMutex);
    if (state.registered.count(base) != 0)
    {
        return kStoreLevelBadArguments;
    }
    int32_t code = 0;
    auto const start = Clock::now();
    try
    {
        code = state.client->register_buffer(base, static_cast<size_t>(bytes));
    }
    catch (std::exception const&)
    {
        code = kStoreLevelCallFailed;
    }
    state.registerMicros.fetch_add(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count(), std::memory_order_relaxed);
    if (code == 0)
    {
        state.registered.emplace(base, bytes);
        state.registeredBytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    return code;
}

int32_t StoreLevelIo::unregisterMemory(void* base)
{
    State& state = *mState;
    std::lock_guard<std::mutex> lock(state.registryMutex);
    auto const found = state.registered.find(base);
    if (found == state.registered.end())
    {
        return kStoreLevelBadArguments;
    }
    int32_t code = 0;
    try
    {
        code = state.client->unregister_buffer(base);
    }
    catch (std::exception const&)
    {
        code = kStoreLevelCallFailed;
    }
    if (code == 0)
    {
        state.registeredBytes.fetch_sub(found->second, std::memory_order_relaxed);
        state.registered.erase(found);
    }
    return code;
}

int32_t StoreLevelIo::configure(uint32_t numPoolGroups, uint64_t const* slotBytes, uint64_t const* numSlots)
{
    State& state = *mState;
    if (numPoolGroups == 0 || slotBytes == nullptr || numSlots == nullptr)
    {
        return kStoreLevelBadArguments;
    }
    for (uint32_t pg = 0; pg < numPoolGroups; ++pg)
    {
        if (slotBytes[pg] == 0 || slotBytes[pg] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        {
            return kStoreLevelBadArguments;
        }
    }
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (state.closed || state.configured.load() || state.configuring.exchange(true))
        {
            return kStoreLevelBadArguments;
        }
    }
    auto const start = Clock::now();
    state.slotBytes.assign(slotBytes, slotBytes + numPoolGroups);
    state.numSlots.assign(numSlots, numSlots + numPoolGroups);
    state.writtenBits.clear();
    state.lostBits.clear();
    for (uint32_t pg = 0; pg < numPoolGroups; ++pg)
    {
        size_t const words = static_cast<size_t>((numSlots[pg] + 63) / 64);
        state.writtenBits.emplace_back(std::make_unique<std::atomic<uint64_t>[]>(words));
        state.lostBits.emplace_back(std::make_unique<std::atomic<uint64_t>[]>(words));
        for (size_t w = 0; w < words; ++w)
        {
            state.writtenBits.back()[w].store(0, std::memory_order_relaxed);
            state.lostBits.back()[w].store(0, std::memory_order_relaxed);
        }
    }
    if (state.striped())
    {
        try
        {
            state.placement.clear();
            state.stripeShares.clear();
            for (std::string const& segment : state.options.stripeSegments)
            {
                state.stripeShares.push_back(StripeShare{.segment = segment});
            }
            for (uint32_t pg = 0; pg < numPoolGroups; ++pg)
            {
                state.placement.push_back(stripePlacement(numSlots[pg], state.options.stripeWeights));
                for (uint8_t const segment : state.placement.back())
                {
                    state.stripeShares[segment].slots += 1;
                    state.stripeShares[segment].bytes += slotBytes[pg];
                }
            }
        }
        catch (std::exception const&)
        {
            // Out of memory: the weights were checked by the constructor.
            state.configuring.store(false);
            return kStoreLevelBadArguments;
        }
    }
    int32_t code = state.options.preallocate ? state.preallocate() : 0;
    if (code == 0)
    {
        code = state.selfTest();
    }
    state.configureMicros.store(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count(), std::memory_order_relaxed);
    if (code != 0)
    {
        state.configuring.store(false);
        return code;
    }
    state.configured.store(true, std::memory_order_release);
    return 0;
}

void StoreLevelIo::submit(TllmKvStoreOp const* op)
{
    State& state = *mState;
    if (op == nullptr)
    {
        state.fatal(nullptr, 0, 0, "-", kStoreLevelBadArguments, "submit", 0, "no op");
        return;
    }
    char const* problem = nullptr;
    if (!state.configured.load(std::memory_order_acquire))
    {
        problem = "submitted before configure";
    }
    else if (op->kind != TLLM_KV_STORE_OP_PUT && op->kind != TLLM_KV_STORE_OP_GET)
    {
        problem = "unknown op kind";
    }
    else if (op->numRows == 0 || op->numRows > kMaxRowsPerOp || op->rows == nullptr)
    {
        problem = "bad row count";
    }
    else if (op->doneWord == nullptr)
    {
        problem = "no done word";
    }
    else
    {
        for (uint32_t i = 0; i < op->numRows && problem == nullptr; ++i)
        {
            TllmKvStoreRow const& row = op->rows[i];
            if (row.poolGroup >= state.slotBytes.size() || row.slot >= state.numSlots[row.poolGroup])
            {
                problem = "row outside the layout";
            }
            else if (row.address == 0)
            {
                problem = "row without an address";
            }
        }
    }
    if (problem != nullptr)
    {
        state.fatal(nullptr, op->seq, op->kind, "-", kStoreLevelBadArguments, "submit", 0, problem);
        return;
    }
    auto copied = std::make_shared<Op>();
    copied->seq = op->seq;
    copied->kind = op->kind;
    copied->rows.assign(op->rows, op->rows + op->numRows);
    copied->doneWord = op->doneWord;
    copied->doneValue = op->doneValue;
    size_t const perCall = state.options.rowsPerCall;
    std::vector<Call> calls;
    if (state.striped() && op->kind == TLLM_KV_STORE_OP_PUT)
    {
        // Each put call names one segment: the rows grouped by segment, then cut at perCall.
        auto const segmentOfRow
            = [&state](TllmKvStoreRow const& row) { return state.segmentOf(row.poolGroup, row.slot); };
        std::stable_sort(copied->rows.begin(), copied->rows.end(),
            [&](TllmKvStoreRow const& a, TllmKvStoreRow const& b) { return segmentOfRow(a) < segmentOfRow(b); });
        for (size_t begin = 0; begin < copied->rows.size();)
        {
            int32_t const segment = segmentOfRow(copied->rows[begin]);
            size_t end = begin + 1;
            while (end < copied->rows.size() && end - begin < perCall && segmentOfRow(copied->rows[end]) == segment)
            {
                ++end;
            }
            calls.push_back(Call{copied, begin, end, segment});
            begin = end;
        }
    }
    else
    {
        for (size_t begin = 0; begin < copied->rows.size(); begin += perCall)
        {
            calls.push_back(Call{copied, begin, std::min(copied->rows.size(), begin + perCall)});
        }
    }
    copied->callsLeft.store(calls.size(), std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (state.closed)
        {
            problem = "submitted after close";
        }
        else
        {
            std::deque<Call>& queue = op->kind == TLLM_KV_STORE_OP_PUT ? state.puts : state.gets;
            for (Call& call : calls)
            {
                queue.push_back(std::move(call));
            }
            uint64_t const queued = state.queuedOps.fetch_add(1, std::memory_order_relaxed) + 1;
            uint64_t most = state.maxQueuedOps.load(std::memory_order_relaxed);
            while (queued > most && !state.maxQueuedOps.compare_exchange_weak(most, queued))
            {
            }
        }
    }
    if (problem != nullptr)
    {
        state.fatal(nullptr, op->seq, op->kind, "-", kStoreLevelBadArguments, "submit", 0, problem);
        return;
    }
    state.work.notify_all();
}

uint64_t StoreLevelIo::drain(double timeoutS)
{
    State& state = *mState;
    std::unique_lock<std::mutex> lock(state.mutex);
    state.idle.wait_for(lock, durationOf(timeoutS),
        [&] { return state.queuedOps.load(std::memory_order_relaxed) == 0 && state.running == 0; });
    return state.queuedOps.load(std::memory_order_relaxed);
}

void StoreLevelIo::stats(TllmKvStoreLevelIoStats* out)
{
    if (out == nullptr)
    {
        return;
    }
    State const& state = *mState;
    auto const load = [](std::atomic<uint64_t> const& value) { return value.load(std::memory_order_relaxed); };
    out->putOps = load(state.putOps);
    out->putRows = load(state.putRows);
    out->putBytes = load(state.putBytes);
    out->getOps = load(state.getOps);
    out->getRows = load(state.getRows);
    out->getBytes = load(state.getBytes);
    out->retries = load(state.retries);
    out->queuedOps = load(state.queuedOps);
    out->maxQueuedOps = load(state.maxQueuedOps);
    out->putP50Us = state.putLatency.percentile(0.50);
    out->putP99Us = state.putLatency.percentile(0.99);
    out->getP50Us = state.getLatency.percentile(0.50);
    out->getP99Us = state.getLatency.percentile(0.99);
}

uint64_t StoreLevelIo::slotsWritten() const noexcept
{
    return mState->slotsWritten.load(std::memory_order_relaxed);
}

StoreLevelIo::Counters StoreLevelIo::counters() const noexcept
{
    State const& state = *mState;
    auto const load = [](std::atomic<uint64_t> const& value) { return value.load(std::memory_order_relaxed); };
    return Counters{.leaseExpiredGets = load(state.leaseExpiredGets),
        .putRowsReallocated = load(state.putRowsReallocated),
        .degradeEvents = load(state.degradeEvents),
        .degradedPutOps = load(state.degradedPutOps),
        .degradedPutRows = load(state.degradedPutRows),
        .degradedGetOps = load(state.degradedGetOps),
        .degradedGetRows = load(state.degradedGetRows),
        .lostSlotGetRows = load(state.lostSlotGetRows),
        .breakerTrips = load(state.breakerTrips),
        .breakerSkippedRows = load(state.breakerSkippedRows),
        .lostSlots = load(state.lostSlots)};
}

std::vector<std::string> StoreLevelIo::degradeRecords() const
{
    std::lock_guard<std::mutex> lock(mState->degradeMutex);
    return mState->degradeRecords;
}

bool StoreLevelIo::slotLost(uint32_t poolGroup, uint64_t slot) const
{
    State const& state = *mState;
    if (!state.configured.load(std::memory_order_acquire) || poolGroup >= state.numSlots.size()
        || slot >= state.numSlots[poolGroup])
    {
        return false;
    }
    return state.isLost(TllmKvStoreRow{poolGroup, 0, slot, 0});
}

StoreLevelIo::BringUp StoreLevelIo::bringUp() const noexcept
{
    State const& state = *mState;
    return BringUp{.registeredBytes = state.registeredBytes.load(std::memory_order_relaxed),
        .registerMicros = state.registerMicros.load(std::memory_order_relaxed),
        .configureMicros = state.configureMicros.load(std::memory_order_relaxed)};
}

std::vector<std::pair<uint64_t, uint64_t>> StoreLevelIo::layout() const
{
    State const& state = *mState;
    std::vector<std::pair<uint64_t, uint64_t>> groups;
    if (state.configured.load(std::memory_order_acquire))
    {
        for (size_t pg = 0; pg < state.slotBytes.size(); ++pg)
        {
            groups.emplace_back(state.slotBytes[pg], state.numSlots[pg]);
        }
    }
    return groups;
}

std::vector<StoreLevelIo::StripeShare> StoreLevelIo::stripeLayout() const
{
    State const& state = *mState;
    if (!state.configured.load(std::memory_order_acquire))
    {
        return {};
    }
    return state.stripeShares;
}

std::vector<std::string> StoreLevelIo::fatalRecords() const
{
    std::lock_guard<std::mutex> lock(mState->fatalMutex);
    return mState->fatalRecords;
}

long StoreLevelIo::removeAll()
{
    // By name, in chunks: every object is a slot key (the self-test uses slot 0), and a regex removal would scan every
    // key of every shard under the master's shard locks.
    constexpr uint64_t kKeysPerCall = 1024;
    State& state = *mState;
    long removed = 0;
    long firstError = 0;
    mirror::Keys keys;
    for (uint32_t pg = 0; pg < state.numSlots.size(); ++pg)
    {
        for (uint64_t first = 0; first < state.numSlots[pg]; first += kKeysPerCall)
        {
            uint64_t const last = std::min(state.numSlots[pg], first + kKeysPerCall);
            keys.clear();
            for (uint64_t slot = first; slot < last; ++slot)
            {
                keys.push_back(state.keyOf(pg, slot));
            }
            std::vector<int> codes;
            try
            {
                codes = state.client->batchRemove(keys, /*force=*/true);
            }
            catch (std::exception const&)
            {
                return kStoreLevelCallFailed;
            }
            if (codes.size() != keys.size())
            {
                return kStoreLevelCallFailed;
            }
            for (int const code : codes)
            {
                if (code == mirror::kOk)
                {
                    ++removed;
                }
                else if (code != mirror::kObjectNotFound && firstError == 0)
                {
                    firstError = code;
                }
            }
        }
    }
    return firstError != 0 ? firstError : removed;
}

uint64_t StoreLevelIo::close(double timeoutS)
{
    State& state = *mState;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (state.closed)
        {
            return state.pendingAtClose;
        }
    }
    uint64_t const pending = drain(timeoutS);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.closed = true;
        state.stopping = true;
        state.pendingAtClose = pending;
        state.puts.clear();
        state.gets.clear();
    }
    state.work.notify_all();
    for (auto& thread : state.threads)
    {
        if (thread.joinable())
        {
            thread.join();
        }
    }
    return pending;
}

} // namespace tensorrt_llm::mooncake_store_worker
