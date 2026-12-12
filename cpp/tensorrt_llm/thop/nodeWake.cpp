/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// The native implementation of NodeWakeGroup (tensorrt_llm/_torch/pyexecutor/cpu_wake.py), which calls these
// functions through ctypes. Both words live in a shared-memory segment that several processes of one node map:
// `word` holds the published value and is the futex word; `waiters` counts the processes that are about to park on
// it or are parked.
//
//   publisher: store word (seq_cst); load waiters (seq_cst); FUTEX_WAKE only if waiters > 0.
//   waiter:    add 1 to waiters (seq_cst); load word (seq_cst); FUTEX_WAIT while word == last; subtract 1.
//
// In the single total order of these seq_cst operations, either the waiter's load follows the publisher's store, so
// the waiter sees the new value and does not park, or the publisher's load follows the waiter's increment, so the
// publisher makes the wake call; a value that changes before the waiter sleeps makes FUTEX_WAIT return EAGAIN. No
// wake is lost, and a publish with nobody parked makes no system call. The futex is shared, without
// FUTEX_PRIVATE_FLAG, because the waiters are other processes. A leader that wakes remote followers too publishes the
// same words through NIQL's wake group (niql_wake_group_send), which follows this rule.

#if defined(__linux__)

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <ctime>

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#define TLLM_NODE_WAKE_EXPORT extern "C" __attribute__((visibility("default")))

namespace
{

// Indices of the per-process counters that trtllm_node_wake_counters reports.
enum Counter : int
{
    kPublishes = 0,
    kWakeCalls,
    kWakesSkipped,
    kParks,
    kRecheckReady,
    kNumCounters
};

std::array<std::atomic<uint64_t>, kNumCounters> sCounters{};

// The two shared words are plain integers in memory that Python mapped; they are accessed in place. Lock-free atomics
// are address-free, so every process that maps the segment sees the same atomic object. The waits are the shared
// futex calls below, never atomic_ref's wait and notify: those are process-local (libstdc++ waits on a private futex
// and skips the wake when its own process has no waiter), so a wake across processes could be lost.
using SharedWord = std::atomic_ref<uint32_t>;
static_assert(SharedWord::is_always_lock_free, "the node wake words are shared between processes");

constexpr uint32_t kOneWaiter = 1;
constexpr uint64_t kOneEvent = 1;
constexpr int64_t kNanosecondsPerSecond = 1000000000;

void bump(Counter counter)
{
    sCounters[counter].fetch_add(kOneEvent, std::memory_order_relaxed);
}

// Returns the system call's result, or -errno.
int futexCall(uint32_t* word, int op, uint32_t value, timespec const* timeout)
{
    long const result = syscall(SYS_futex, word, op, value, timeout, nullptr, 0);
    return result < 0 ? -errno : static_cast<int>(result);
}

} // namespace

// Publishes `value` and wakes every parked waiter. With `force` set, makes the wake call even when no waiter is
// counted. Returns 1 if a wake system call was made, 0 if none was needed, or -errno.
TLLM_NODE_WAKE_EXPORT int trtllm_node_wake_publish(uint32_t* word, uint32_t* waiters, uint32_t value, int force)
{
    bump(kPublishes);
    SharedWord(*word).store(value, std::memory_order_seq_cst);
    if (force == 0 && SharedWord(*waiters).load(std::memory_order_seq_cst) == 0)
    {
        bump(kWakesSkipped);
        return 0;
    }
    bump(kWakeCalls);
    int const result = futexCall(word, FUTEX_WAKE, INT_MAX, nullptr);
    return result < 0 ? result : 1;
}

// Parks once while `*word == last`, for at most `timeoutNs` nanoseconds (no limit if negative). Returns 0 when the
// value already differed, after a wake, or after a spurious return; otherwise -errno (EAGAIN: the value changed before
// the sleep; EINTR; ETIMEDOUT). The caller re-reads the value and decides whether to park again.
TLLM_NODE_WAKE_EXPORT int trtllm_node_wake_park(uint32_t* word, uint32_t* waiters, uint32_t last, int64_t timeoutNs)
{
    SharedWord const waiterCount{*waiters};
    waiterCount.fetch_add(kOneWaiter, std::memory_order_seq_cst);
    if (SharedWord(*word).load(std::memory_order_seq_cst) != last)
    {
        waiterCount.fetch_sub(kOneWaiter, std::memory_order_seq_cst);
        bump(kRecheckReady);
        return 0;
    }
    timespec const timeout{.tv_sec = timeoutNs / kNanosecondsPerSecond, .tv_nsec = timeoutNs % kNanosecondsPerSecond};
    bump(kParks);
    int const result = futexCall(word, FUTEX_WAIT, last, timeoutNs < 0 ? nullptr : &timeout);
    waiterCount.fetch_sub(kOneWaiter, std::memory_order_seq_cst);
    return result < 0 ? result : 0;
}

// Copies up to `size` of this process's counters into `out`: publishes, wake system calls, publishes that needed no
// wake, parks (FUTEX_WAIT calls), and parks avoided because the value changed after the waiter was counted. Returns
// the number copied.
TLLM_NODE_WAKE_EXPORT int trtllm_node_wake_counters(uint64_t* out, int size)
{
    int const count = std::min(size, static_cast<int>(kNumCounters));
    for (int i = 0; i < count; ++i)
    {
        out[i] = sCounters[i].load(std::memory_order_relaxed);
    }
    return count;
}

#endif // defined(__linux__)
