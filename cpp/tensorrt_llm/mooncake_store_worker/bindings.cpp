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

// tensorrt_llm.mooncake_store_worker: the IO of the KVCMv2 store level for pyexecutor/kv_cache/store_tier.py.
//
// GIL rule: every call holds the GIL and returns in microseconds, except drain and stop given time to
// wait, which wait without it. Under a busy Python thread, a short call that released the GIL would
// wait a whole switch interval (5 ms) to take it back. Nothing here blocks a Python thread in native
// code otherwise: a daemon thread taking the GIL back during interpreter finalization is ended by
// pthread_exit, whose unwinding through a native frame that may not throw ends the process.

#include "mooncakeClientAbi.h"
#include "sdkObjectClient.h"
#include "storeLevelIo.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace tensorrt_llm::mooncake_store_worker;

namespace
{

constexpr char const* kClientCapsuleName = "mooncake.PyClient.shared_ptr";

// blob/mooncake_setup.py STORE_WORKER_API_VERSION must equal this: bump it with any change Python sees,
// so that a stale module is refused at startup instead of failing on the executor thread.
constexpr int kApiVersion = 10;

//! The client a MooncakeDistributedStore client capsule (`_get_pyclient_capsule()`) holds.
std::shared_ptr<mirror::PyClient> clientOfCapsule(nb::handle capsule)
{
    if (capsule.is_none())
    {
        throw std::runtime_error("the Mooncake store has no client");
    }
    void* held = PyCapsule_GetPointer(capsule.ptr(), kClientCapsuleName);
    if (held == nullptr)
    {
        throw nb::python_error();
    }
    return sharedClientOfCapsule(held);
}

StoreLevelIoOptions storeLevelOptionsOf(std::string keyStem, std::vector<std::string> preferredSegments, int putThreads,
    int getThreads, size_t rowsPerCall, size_t preallocRowsPerCall, bool preallocate, double retryBudgetS,
    std::string const& fatalMode, double breakerS, std::vector<std::string> stripeSegments,
    std::vector<uint64_t> stripeWeights)
{
    StoreLevelFatalMode mode{};
    if (fatalMode == "abort")
    {
        mode = StoreLevelFatalMode::kAbort;
    }
    else if (fatalMode == "record")
    {
        mode = StoreLevelFatalMode::kRecord;
    }
    else if (fatalMode == "degrade")
    {
        mode = StoreLevelFatalMode::kDegrade;
    }
    else
    {
        throw std::invalid_argument("fatal_mode must be 'abort', 'record' or 'degrade', got '" + fatalMode + "'");
    }
    return StoreLevelIoOptions{.keyStem = std::move(keyStem),
        .preferredSegments = std::move(preferredSegments),
        .stripeSegments = std::move(stripeSegments),
        .stripeWeights = std::move(stripeWeights),
        .putThreads = putThreads,
        .getThreads = getThreads,
        .rowsPerCall = rowsPerCall,
        .preallocRowsPerCall = preallocRowsPerCall,
        .preallocate = preallocate,
        .retryBudgetS = retryBudgetS,
        .fatalMode = mode,
        .breakerS = breakerS};
}

std::map<std::string, uint64_t> storeLevelStatsOf(StoreLevelIo& io)
{
    TllmKvStoreLevelIoStats stats{};
    io.table()->stats(io.table()->ctx, &stats);
    return {{"put_ops", stats.putOps}, {"put_rows", stats.putRows}, {"put_bytes", stats.putBytes},
        {"get_ops", stats.getOps}, {"get_rows", stats.getRows}, {"get_bytes", stats.getBytes},
        {"retries", stats.retries}, {"queued_ops", stats.queuedOps}, {"max_queued_ops", stats.maxQueuedOps},
        {"put_p50_us", stats.putP50Us}, {"put_p99_us", stats.putP99Us}, {"get_p50_us", stats.getP50Us},
        {"get_p99_us", stats.getP99Us}, {"slots_written", io.slotsWritten()},
        {"lease_expired_gets", io.counters().leaseExpiredGets},
        {"put_rows_reallocated", io.counters().putRowsReallocated}, {"degrade_events", io.counters().degradeEvents},
        {"degraded_put_ops", io.counters().degradedPutOps}, {"degraded_put_rows", io.counters().degradedPutRows},
        {"degraded_get_ops", io.counters().degradedGetOps}, {"degraded_get_rows", io.counters().degradedGetRows},
        {"lost_slot_get_rows", io.counters().lostSlotGetRows}, {"breaker_trips", io.counters().breakerTrips},
        {"breaker_skipped_rows", io.counters().breakerSkippedRows}, {"lost_slots", io.counters().lostSlots},
        {"registered_bytes", io.bringUp().registeredBytes}, {"register_us", io.bringUp().registerMicros},
        {"configure_us", io.bringUp().configureMicros}};
}

} // namespace

NB_MODULE(mooncake_store_worker, m)
{
    m.doc() = "Mooncake store calls on C++ threads that never hold the GIL";
    m.attr("API_VERSION") = kApiVersion;
    // Python keeps each StoreLevelIo referenced until the KV cache manager closes it, at the latest at
    // interpreter exit.
    nb::set_leak_warnings(false);

    m.attr("STORE_LEVEL_IO_ABI_VERSION") = TLLM_KV_STORE_LEVEL_IO_ABI_VERSION;
    m.attr("STORE_OP_PUT") = static_cast<int>(TLLM_KV_STORE_OP_PUT);
    m.attr("STORE_OP_GET") = static_cast<int>(TLLM_KV_STORE_OP_GET);
    m.attr("STORE_DONE_FAILED") = static_cast<uint32_t>(TLLM_KV_STORE_DONE_FAILED);

    // The IO table of a KVCMv2 store level. KVCMv2 calls the table (attach_store_level_io(table_address()));
    // Python only builds it, reads its stats, removes its objects and closes it. The `_test_*` methods drive
    // the table's entries the way KVCMv2 does, for tests without KVCMv2.
    nb::class_<StoreLevelIo>(m, "StoreLevelIo")
        .def(
            "__init__",
            [](StoreLevelIo* io, nb::handle capsule, std::string keyStem, std::vector<std::string> preferredSegments,
                int putThreads, int getThreads, size_t rowsPerCall, size_t preallocRowsPerCall, bool preallocate,
                double retryBudgetS, std::string const& fatalMode, double breakerS,
                std::vector<std::string> stripeSegments, std::vector<uint64_t> stripeWeights)
            {
                new (io) StoreLevelIo(clientOfCapsule(capsule),
                    storeLevelOptionsOf(std::move(keyStem), std::move(preferredSegments), putThreads, getThreads,
                        rowsPerCall, preallocRowsPerCall, preallocate, retryBudgetS, fatalMode, breakerS,
                        std::move(stripeSegments), std::move(stripeWeights)));
            },
            nb::arg("capsule"), nb::arg("key_stem"), nb::arg("preferred_segments"), nb::arg("put_threads") = 3,
            nb::arg("get_threads") = 2, nb::arg("rows_per_call") = 256, nb::arg("prealloc_rows_per_call") = 1024,
            nb::arg("preallocate") = true, nb::arg("retry_budget_s") = 5.0, nb::arg("fatal_mode") = "abort",
            nb::arg("breaker_s") = 30.0, nb::arg("stripe_segments") = std::vector<std::string>{},
            nb::arg("stripe_weights") = std::vector<uint64_t>{})
        .def_static(
            "over_sdk_object",
            [](nb::object sdk, std::string keyStem, std::vector<std::string> preferredSegments, int putThreads,
                int getThreads, size_t rowsPerCall, size_t preallocRowsPerCall, bool preallocate, double retryBudgetS,
                std::string const& fatalMode, double breakerS, std::vector<std::string> stripeSegments,
                std::vector<uint64_t> stripeWeights)
            {
                return new StoreLevelIo(clientOverSdkObject(std::move(sdk)),
                    storeLevelOptionsOf(std::move(keyStem), std::move(preferredSegments), putThreads, getThreads,
                        rowsPerCall, preallocRowsPerCall, preallocate, retryBudgetS, fatalMode, breakerS,
                        std::move(stripeSegments), std::move(stripeWeights)));
            },
            nb::arg("sdk"), nb::arg("key_stem"), nb::arg("preferred_segments"), nb::arg("put_threads") = 3,
            nb::arg("get_threads") = 2, nb::arg("rows_per_call") = 256, nb::arg("prealloc_rows_per_call") = 1024,
            nb::arg("preallocate") = true, nb::arg("retry_budget_s") = 5.0, nb::arg("fatal_mode") = "abort",
            nb::arg("breaker_s") = 30.0, nb::arg("stripe_segments") = std::vector<std::string>{},
            nb::arg("stripe_weights") = std::vector<uint64_t>{}, nb::rv_policy::take_ownership,
            "For tests: an IO whose store calls go to `sdk`'s methods of the same names.")
        .def("table_address", [](StoreLevelIo& io) { return reinterpret_cast<uintptr_t>(io.table()); })
        .def("stats", &storeLevelStatsOf)
        .def("layout", &StoreLevelIo::layout)
        .def(
            "stripe_layout",
            [](StoreLevelIo& io)
            {
                std::vector<std::tuple<std::string, uint64_t, uint64_t>> shares;
                for (auto const& share : io.stripeLayout())
                {
                    shares.emplace_back(share.segment, share.slots, share.bytes);
                }
                return shares;
            },
            "(segment, slots, bytes) of each stripe segment once configured; empty without striping.")
        .def("fatal_records", &StoreLevelIo::fatalRecords)
        .def("degrade_records", &StoreLevelIo::degradeRecords)
        .def("slot_lost", &StoreLevelIo::slotLost, nb::arg("pool_group"), nb::arg("slot"))
        .def("remove_all", &StoreLevelIo::removeAll, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "close",
            [](StoreLevelIo& io, double timeoutS)
            {
                uint64_t pending = 0;
                {
                    nb::gil_scoped_release release;
                    pending = io.close(timeoutS);
                }
                if (pending != 0)
                {
                    throw std::runtime_error("store level IO closed with " + std::to_string(pending)
                        + " ops still pending after " + std::to_string(timeoutS) + " s");
                }
            },
            nb::arg("timeout_s") = 30.0)
        .def(
            "_test_register",
            [](StoreLevelIo& io, uintptr_t base, uint64_t bytes)
            { return io.table()->registerMemory(io.table()->ctx, reinterpret_cast<void*>(base), bytes); },
            nb::arg("base"), nb::arg("bytes"), nb::call_guard<nb::gil_scoped_release>())
        .def(
            "_test_unregister",
            [](StoreLevelIo& io, uintptr_t base)
            { return io.table()->unregisterMemory(io.table()->ctx, reinterpret_cast<void*>(base)); },
            nb::arg("base"), nb::call_guard<nb::gil_scoped_release>())
        .def(
            "_test_configure",
            [](StoreLevelIo& io, std::vector<uint64_t> const& slotBytes, std::vector<uint64_t> const& numSlots)
            {
                if (slotBytes.size() != numSlots.size())
                {
                    throw std::invalid_argument("slot_bytes and num_slots differ in length");
                }
                nb::gil_scoped_release release;
                return io.table()->configure(
                    io.table()->ctx, static_cast<uint32_t>(slotBytes.size()), slotBytes.data(), numSlots.data());
            },
            nb::arg("slot_bytes"), nb::arg("num_slots"))
        .def(
            "_test_submit",
            [](StoreLevelIo& io, int kind, std::vector<std::tuple<uint32_t, uint64_t, uint64_t>> const& rows,
                uintptr_t doneAddress, uint32_t doneValue, uint64_t seq)
            {
                std::vector<TllmKvStoreRow> table;
                table.reserve(rows.size());
                for (auto const& [poolGroup, slot, address] : rows)
                {
                    table.push_back(TllmKvStoreRow{poolGroup, 0, slot, address});
                }
                TllmKvStoreOp const op{seq, static_cast<uint32_t>(kind), static_cast<uint32_t>(table.size()),
                    table.data(), reinterpret_cast<uint32_t*>(doneAddress), doneValue, 0};
                io.table()->submit(io.table()->ctx, &op);
            },
            nb::arg("kind"), nb::arg("rows"), nb::arg("done_address"), nb::arg("done_value"), nb::arg("seq") = 0)
        .def(
            "_test_drain",
            [](StoreLevelIo& io, double timeoutS) { return io.table()->drain(io.table()->ctx, timeoutS); },
            nb::arg("timeout_s"), nb::call_guard<nb::gil_scoped_release>())
        .def("_test_table_header",
            [](StoreLevelIo& io)
            {
                TllmKvStoreLevelIoV1 const* table = io.table();
                return std::make_tuple(table->abiVersion, table->structBytes, table->maxRowsPerOp);
            });
}
