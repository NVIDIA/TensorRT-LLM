/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/executor/transferAgent.h"

#ifdef ENABLE_NIXL
#include "transferAgent.h"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
namespace kvc = tensorrt_llm::executor::kv_cache;

NB_MODULE(tensorrt_llm_transfer_agent_binding, m)
{
    m.doc() = "TensorRT-LLM Transfer Agent Python bindings (nanobind)";

    // MemoryType enum
    nb::enum_<kvc::MemoryType>(m, "MemoryType")
        .value("DRAM", kvc::MemoryType::kDRAM)
        .value("VRAM", kvc::MemoryType::kVRAM)
        .value("BLK", kvc::MemoryType::kBLK)
        .value("OBJ", kvc::MemoryType::kOBJ)
        .value("FILE", kvc::MemoryType::kFILE);

    // TransferOp enum
    nb::enum_<kvc::TransferOp>(m, "TransferOp")
        .value("READ", kvc::TransferOp::kREAD)
        .value("WRITE", kvc::TransferOp::kWRITE);

    // TransferState enum
    nb::enum_<kvc::TransferState>(m, "TransferState")
        .value("IN_PROGRESS", kvc::TransferState::kIN_PROGRESS)
        .value("SUCCESS", kvc::TransferState::kSUCCESS)
        .value("FAILURE", kvc::TransferState::kFAILURE);

    // MemoryDesc class
    nb::class_<kvc::MemoryDesc>(m, "MemoryDesc")
        .def(nb::init<uintptr_t, size_t, uint32_t>(), nb::arg("addr"), nb::arg("len"), nb::arg("device_id"))
        .def_prop_ro("addr", &kvc::MemoryDesc::getAddr)
        .def_prop_ro("len", &kvc::MemoryDesc::getLen)
        .def_prop_ro("device_id", &kvc::MemoryDesc::getDeviceId);

    // MemoryDescs class
    nb::class_<kvc::MemoryDescs>(m, "MemoryDescs")
        .def(nb::init<kvc::MemoryType, std::vector<kvc::MemoryDesc>>(), nb::arg("type"), nb::arg("descs"))
        // Batch constructor from list of tuples: [(ptr, size, device_id), ...]
        .def(
            "__init__",
            [](kvc::MemoryDescs* self, kvc::MemoryType type,
                std::vector<std::tuple<uintptr_t, size_t, uint32_t>> const& tuples)
            {
                std::vector<kvc::MemoryDesc> descs;
                descs.reserve(tuples.size());
                for (auto const& [addr, len, deviceId] : tuples)
                {
                    descs.emplace_back(addr, len, deviceId);
                }
                new (self) kvc::MemoryDescs(type, std::move(descs));
            },
            nb::arg("type"), nb::arg("tuples"))
        // Classmethod: batch construction from numpy arrays
        .def_static(
            "from_arrays",
            [](kvc::MemoryType type, nb::ndarray<int64_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu> addrs,
                nb::ndarray<int64_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu> sizes,
                nb::ndarray<int32_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu> deviceIds)
            {
                size_t n = addrs.shape(0);
                auto const* a = addrs.data();
                auto const* s = sizes.data();
                auto const* d = deviceIds.data();
                std::vector<kvc::MemoryDesc> descs;
                descs.reserve(n);
                for (size_t i = 0; i < n; ++i)
                {
                    descs.emplace_back(
                        static_cast<uintptr_t>(a[i]), static_cast<size_t>(s[i]), static_cast<uint32_t>(d[i]));
                }
                return kvc::MemoryDescs(type, std::move(descs));
            },
            nb::arg("type"), nb::arg("addrs"), nb::arg("sizes"), nb::arg("device_ids"),
            nb::call_guard<nb::gil_scoped_release>())
        // Classmethod: batch construction with uniform device_id (avoids np.full allocation)
        .def_static(
            "from_arrays_uniform_device",
            [](kvc::MemoryType type, nb::ndarray<int64_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu> addrs,
                nb::ndarray<int64_t const, nb::ndim<1>, nb::c_contig, nb::device::cpu> sizes, uint32_t deviceId)
            {
                size_t n = addrs.shape(0);
                auto const* a = addrs.data();
                auto const* s = sizes.data();
                std::vector<kvc::MemoryDesc> descs;
                descs.reserve(n);
                for (size_t i = 0; i < n; ++i)
                {
                    descs.emplace_back(static_cast<uintptr_t>(a[i]), static_cast<size_t>(s[i]), deviceId);
                }
                return kvc::MemoryDescs(type, std::move(descs));
            },
            nb::arg("type"), nb::arg("addrs"), nb::arg("sizes"), nb::arg("device_id"),
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("type", &kvc::MemoryDescs::getType)
        .def_prop_ro("descs", &kvc::MemoryDescs::getDescs);

    // AgentDesc class
    nb::class_<kvc::AgentDesc>(m, "AgentDesc")
        .def(
            "__init__",
            [](kvc::AgentDesc* self, nb::bytes data)
            {
                std::string str(data.c_str(), data.size());
                new (self) kvc::AgentDesc{std::move(str)};
            },
            nb::arg("backend_agent_desc"))
        .def(nb::init<std::string>(), nb::arg("backend_agent_desc"))
        .def_prop_ro("backend_agent_desc",
            [](kvc::AgentDesc const& self)
            {
                auto const& desc = self.getBackendAgentDesc();
                return nb::bytes(desc.data(), desc.size());
            })
        .def("serialize",
            [](kvc::AgentDesc const& self)
            {
                auto s = self.serialize();
                return nb::bytes(s.data(), s.size());
            })
        .def_static(
            "deserialize",
            [](nb::bytes data)
            {
                std::string str(data.c_str(), data.size());
                return kvc::AgentDesc::deserialize(str);
            },
            nb::arg("data"))
        .def_prop_ro("direct_peer_copy_export",
            [](kvc::AgentDesc const& self)
            {
                auto const& exported = self.getDirectPeerCopyExport();
                return nb::bytes(exported.data(), exported.size());
            });

    // TransferRequest class
    //
    // NOTE: The constructor uses std::move to transfer ownership of src_descs / dst_descs
    // into the TransferRequest.  This avoids an O(n) copy of the internal
    // std::vector<MemoryDesc> (24 bytes * n).  For 40k descriptors this saves ~937 KB
    // of memcpy and turns a ~58 us copy into an O(1) pointer swap (~0.4 us).
    //
    // IMPORTANT: After construction, the Python MemoryDescs objects passed as src_descs
    // and dst_descs are left in a moved-from state — their internal descriptor list
    // becomes empty.  Do NOT access them after passing to TransferRequest.
    nb::class_<kvc::TransferRequest>(m, "TransferRequest")
        .def(
            "__init__",
            [](kvc::TransferRequest* self, kvc::TransferOp op, kvc::TransferDescs& srcDescs,
                kvc::TransferDescs& dstDescs, std::string const& remoteName,
                std::optional<kvc::SyncMessage> syncMessage) {
                new (self) kvc::TransferRequest(
                    op, std::move(srcDescs), std::move(dstDescs), remoteName, std::move(syncMessage));
            },
            nb::arg("op"), nb::arg("src_descs"), nb::arg("dst_descs"), nb::arg("remote_name"),
            nb::arg("sync_message") = std::nullopt)
        .def_prop_ro("op", &kvc::TransferRequest::getOp)
        .def_prop_ro("src_descs", &kvc::TransferRequest::getSrcDescs)
        .def_prop_ro("dst_descs", &kvc::TransferRequest::getDstDescs)
        .def_prop_ro("remote_name", &kvc::TransferRequest::getRemoteName)
        .def_prop_ro("sync_message", &kvc::TransferRequest::getSyncMessage);

    // TransferStatus base class - release GIL for potentially blocking operations.
    // All concrete subclasses (Nixl, Mooncake) perform blocking waits, so releasing
    // the GIL here is safe and necessary for correct behavior when the concrete
    // subclass type is not directly registered (e.g., agents created via factory).
    nb::class_<kvc::TransferStatus>(m, "TransferStatus")
        .def("is_completed", &kvc::TransferStatus::isCompleted, nb::call_guard<nb::gil_scoped_release>())
        .def("wait", &kvc::TransferStatus::wait, nb::arg("timeout_ms") = -1, nb::call_guard<nb::gil_scoped_release>())
        // Releasing the request handle waits for the backend agent's lock, which load_remote_agent
        // holds for the whole metadata load. BindingsNixlTransferStatus.__del__ (nixl/_agent_cpp.py)
        // calls this before the status is destroyed, so that wait does not hold the GIL.
        .def("release", &kvc::TransferStatus::release, nb::call_guard<nb::gil_scoped_release>())
        .def("wait_for_bounce_scatter_drain", &kvc::TransferStatus::waitForBounceScatterDrain, nb::arg("timeout_ms"),
            nb::call_guard<nb::gil_scoped_release>())
        // Failure detail for the last terminal state (empty if unavailable). Named to match the
        // lookup in BindingsNixlTransferStatus.last_status_str (nixl/_agent_cpp.py), which is what
        // the Python transceiver's error log reads.
        .def("get_last_status_str", &kvc::TransferStatus::getLastStatusStr);

    nb::enum_<kvc::DirectPeerCopyMethod>(m, "DirectPeerCopyMethod")
        .value("AUTO", kvc::DirectPeerCopyMethod::kAUTO)
        .value("COPY_ENGINE", kvc::DirectPeerCopyMethod::kCOPY_ENGINE)
        .value("SM_KERNEL", kvc::DirectPeerCopyMethod::kSM_KERNEL);

    nb::class_<kvc::DirectPeerCopyConfig>(m, "DirectPeerCopyConfig")
        .def(
            "__init__",
            [](kvc::DirectPeerCopyConfig* self, bool enable, kvc::DirectPeerCopyMethod copyMethod,
                uint64_t copyEngineMinBytes, uint32_t smKernelMaxCtas, double idleUnmapTimeoutS) {
                new (self) kvc::DirectPeerCopyConfig{
                    enable, copyMethod, copyEngineMinBytes, smKernelMaxCtas, idleUnmapTimeoutS};
            },
            nb::arg("enable") = kvc::DirectPeerCopyConfig{}.enable,
            nb::arg("copy_method") = kvc::DirectPeerCopyConfig{}.copyMethod,
            nb::arg("copy_engine_min_bytes") = kvc::DirectPeerCopyConfig{}.copyEngineMinBytes,
            nb::arg("sm_kernel_max_ctas") = kvc::DirectPeerCopyConfig{}.smKernelMaxCtas,
            nb::arg("idle_unmap_timeout_s") = kvc::DirectPeerCopyConfig{}.idleUnmapTimeoutS)
        .def_rw("enable", &kvc::DirectPeerCopyConfig::enable)
        .def_rw("copy_method", &kvc::DirectPeerCopyConfig::copyMethod)
        .def_rw("copy_engine_min_bytes", &kvc::DirectPeerCopyConfig::copyEngineMinBytes)
        .def_rw("sm_kernel_max_ctas", &kvc::DirectPeerCopyConfig::smKernelMaxCtas)
        .def_rw("idle_unmap_timeout_s", &kvc::DirectPeerCopyConfig::idleUnmapTimeoutS);

    // BaseAgentConfig struct
    nb::class_<kvc::BaseAgentConfig>(m, "BaseAgentConfig")
        .def(nb::init<>())
        .def(
            "__init__",
            [](kvc::BaseAgentConfig* self, std::string name, bool use_prog_thread, bool multi_thread,
                bool use_listen_thread, bool enable_telemetry,
                std::unordered_map<std::string, std::string> backend_params, std::optional<int> rank,
                std::optional<int> world_size, size_t agent_buffer_size_mb,
                std::unordered_map<std::string, std::string> bounce_params, uint64_t progress_thread_delay_us,
                uint32_t num_workers, bool enable_numa_affinity, std::optional<int> numa_node,
                kvc::DirectPeerCopyConfig direct_peer_copy)
            {
                new (self) kvc::BaseAgentConfig{std::move(name), use_prog_thread, multi_thread, use_listen_thread,
                    enable_telemetry, std::move(backend_params), rank, world_size, agent_buffer_size_mb,
                    std::move(bounce_params), progress_thread_delay_us, num_workers, enable_numa_affinity, numa_node,
                    direct_peer_copy};
            },
            nb::arg("name"), nb::arg("use_prog_thread") = true, nb::arg("multi_thread") = false,
            nb::arg("use_listen_thread") = false, nb::arg("enable_telemetry") = false,
            nb::arg("backend_params") = std::unordered_map<std::string, std::string>{}, nb::arg("rank") = std::nullopt,
            nb::arg("world_size") = std::nullopt, nb::arg("agent_buffer_size_mb") = 0,
            nb::arg("bounce_params") = std::unordered_map<std::string, std::string>{},
            nb::arg("progress_thread_delay_us") = 0, nb::arg("num_workers") = 0,
            nb::arg("enable_numa_affinity") = false, nb::arg("numa_node") = std::nullopt,
            nb::arg("direct_peer_copy") = kvc::DirectPeerCopyConfig{})
        .def_rw("name", &kvc::BaseAgentConfig::mName)
        .def_rw("use_prog_thread", &kvc::BaseAgentConfig::useProgThread)
        .def_rw("multi_thread", &kvc::BaseAgentConfig::multiThread)
        .def_rw("use_listen_thread", &kvc::BaseAgentConfig::useListenThread)
        .def_rw("enable_telemetry", &kvc::BaseAgentConfig::enableTelemetry)
        .def_rw("backend_params", &kvc::BaseAgentConfig::backendParams)
        .def_rw("rank", &kvc::BaseAgentConfig::rank)
        .def_rw("world_size", &kvc::BaseAgentConfig::worldSize)
        .def_rw("agent_buffer_size_mb", &kvc::BaseAgentConfig::agentBufferSizeMb)
        .def_rw("bounce_params", &kvc::BaseAgentConfig::bounceParams)
        .def_rw("progress_thread_delay_us", &kvc::BaseAgentConfig::progressThreadDelayUs)
        .def_rw("num_workers", &kvc::BaseAgentConfig::numWorkers)
        .def_rw("enable_numa_affinity", &kvc::BaseAgentConfig::enableNumaAffinity)
        .def_rw("numa_node", &kvc::BaseAgentConfig::numaNode)
        .def_rw("direct_peer_copy", &kvc::BaseAgentConfig::directPeerCopy);

    // BaseTransferAgent class (abstract base)
    // All transfer-engine operations release the GIL: they may block on NIXL /
    // UCX / network / GPU memory pinning, and holding the GIL across them
    // starves Python listener / progress threads in the same process.
    nb::class_<kvc::BaseTransferAgent>(m, "BaseTransferAgent")
        .def("register_memory", &kvc::BaseTransferAgent::registerMemory, nb::arg("descs"),
            nb::call_guard<nb::gil_scoped_release>())
        .def("deregister_memory", &kvc::BaseTransferAgent::deregisterMemory, nb::arg("descs"),
            nb::call_guard<nb::gil_scoped_release>())
        .def("load_remote_agent",
            nb::overload_cast<std::string const&, kvc::AgentDesc const&>(&kvc::BaseTransferAgent::loadRemoteAgent),
            nb::arg("name"), nb::arg("agent_desc"), nb::call_guard<nb::gil_scoped_release>())
        .def("load_remote_agent_by_connection",
            nb::overload_cast<std::string const&, kvc::ConnectionInfoType const&>(
                &kvc::BaseTransferAgent::loadRemoteAgent),
            nb::arg("name"), nb::arg("connection_info"), nb::call_guard<nb::gil_scoped_release>())
        .def("get_local_agent_desc", &kvc::BaseTransferAgent::getLocalAgentDesc,
            nb::call_guard<nb::gil_scoped_release>())
        .def("invalidate_remote_agent", &kvc::BaseTransferAgent::invalidateRemoteAgent, nb::arg("name"),
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "submit_transfer_requests",
            [](kvc::BaseTransferAgent& self, kvc::TransferRequest const& request)
            { return self.submitTransferRequests(request).release(); },
            nb::arg("request"), nb::rv_policy::take_ownership, nb::call_guard<nb::gil_scoped_release>(),
            nb::keep_alive<0, 1>())
        .def("notify_sync_message", &kvc::BaseTransferAgent::notifySyncMessage, nb::arg("name"),
            nb::arg("sync_message"), nb::call_guard<nb::gil_scoped_release>())
        .def("get_notified_sync_messages", &kvc::BaseTransferAgent::getNotifiedSyncMessages,
            nb::call_guard<nb::gil_scoped_release>())
        .def("get_local_connection_info", &kvc::BaseTransferAgent::getLocalConnectionInfo,
            nb::call_guard<nb::gil_scoped_release>())
        .def("check_remote_descs", &kvc::BaseTransferAgent::checkRemoteDescs, nb::arg("name"), nb::arg("memory_descs"),
            nb::call_guard<nb::gil_scoped_release>());

#ifdef ENABLE_NIXL
    // NixlTransferStatus class - release GIL for blocking operations
    nb::class_<kvc::NixlTransferStatus, kvc::TransferStatus>(m, "NixlTransferStatus")
        .def("is_completed", &kvc::NixlTransferStatus::isCompleted, nb::call_guard<nb::gil_scoped_release>())
        .def("wait", &kvc::NixlTransferStatus::wait, nb::arg("timeout_ms") = -1,
            nb::call_guard<nb::gil_scoped_release>())
        .def("get_last_status", &kvc::NixlTransferStatus::getLastStatus)
        .def("get_last_status_str", &kvc::NixlTransferStatus::getLastStatusStr);

    // NixlTransferAgent class
    nb::class_<kvc::NixlTransferAgent, kvc::BaseTransferAgent>(m, "NixlTransferAgent")
        .def_static("normalize_backend", &kvc::NixlTransferAgent::normalizeBackend, nb::arg("backend"))
        .def_static(
            "parse_cpu_list", [](std::string const& cpuList) { return kvc::NixlTransferAgent::parseCpuList(cpuList); },
            nb::arg("cpu_list"))
        .def(nb::init<kvc::BaseAgentConfig const&>(), nb::arg("config"), nb::call_guard<nb::gil_scoped_release>())
        .def("shutdown", &kvc::NixlTransferAgent::shutdown, nb::call_guard<nb::gil_scoped_release>())
        .def("register_memory", &kvc::NixlTransferAgent::registerMemory, nb::arg("descs"),
            nb::call_guard<nb::gil_scoped_release>())
        .def("deregister_memory", &kvc::NixlTransferAgent::deregisterMemory, nb::arg("descs"),
            nb::call_guard<nb::gil_scoped_release>())
        .def("load_remote_agent",
            nb::overload_cast<std::string const&, kvc::AgentDesc const&>(&kvc::NixlTransferAgent::loadRemoteAgent),
            nb::arg("name"), nb::arg("agent_desc"), nb::call_guard<nb::gil_scoped_release>())
        .def("load_remote_agent_by_connection",
            nb::overload_cast<std::string const&, kvc::ConnectionInfoType const&>(
                &kvc::NixlTransferAgent::loadRemoteAgent),
            nb::arg("name"), nb::arg("connection_info"), nb::call_guard<nb::gil_scoped_release>())
        .def("get_local_agent_desc", &kvc::NixlTransferAgent::getLocalAgentDesc,
            nb::call_guard<nb::gil_scoped_release>())
        .def("get_local_connection_info", &kvc::NixlTransferAgent::getLocalConnectionInfo,
            nb::call_guard<nb::gil_scoped_release>())
        .def("invalidate_remote_agent", &kvc::NixlTransferAgent::invalidateRemoteAgent, nb::arg("name"),
            nb::call_guard<nb::gil_scoped_release>())
        .def(
            "submit_transfer_requests",
            [](kvc::NixlTransferAgent& self, kvc::TransferRequest const& request)
            { return self.submitTransferRequests(request).release(); },
            nb::arg("request"), nb::rv_policy::take_ownership, nb::call_guard<nb::gil_scoped_release>(),
            nb::keep_alive<0, 1>())
        .def("notify_sync_message", &kvc::NixlTransferAgent::notifySyncMessage, nb::arg("name"),
            nb::arg("sync_message"), nb::call_guard<nb::gil_scoped_release>())
        .def("get_notified_sync_messages", &kvc::NixlTransferAgent::getNotifiedSyncMessages,
            nb::call_guard<nb::gil_scoped_release>())
        .def("check_remote_descs", &kvc::NixlTransferAgent::checkRemoteDescs, nb::arg("name"), nb::arg("memory_descs"),
            nb::call_guard<nb::gil_scoped_release>())
        // Programmatic bounce v2 observability (deployment checks and tests; no log parsing).
        .def_prop_ro("bounce_enabled", &kvc::NixlTransferAgent::isBounceEnabled)
        .def("set_scatter_order_stream", &kvc::NixlTransferAgent::setScatterOrderStream, nb::arg("stream"),
            nb::call_guard<nb::gil_scoped_release>())
        .def("peer_supports_bounce", &kvc::NixlTransferAgent::peerSupportsBounce, nb::arg("name"),
            nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("bounce_submit_count", &kvc::NixlTransferAgent::getBounceSubmitCount)
        .def_prop_ro("bounce_reject_count", &kvc::NixlTransferAgent::getBounceRejectCount)
        .def_prop_ro("bounce_reject_counts",
            [](kvc::NixlTransferAgent const& self)
            {
                // Python dicts keep insertion order, so filling by index yields BounceRejectReason
                // (evaluation) order — more useful than the alphabetical order a std::map would give.
                nb::dict out;
                auto const counts = self.getBounceRejectCounts();
                for (std::size_t i = 0; i < counts.size(); ++i)
                {
                    out[nb::str(kvc::NixlTransferAgent::bounceRejectReasonName(
                        static_cast<kvc::bounce::BounceRejectReason>(i)))]
                        = nb::int_(counts[i]);
                }
                return out;
            })
        .def_prop_ro("progress_thread_delay_us", &kvc::NixlTransferAgent::getProgressThreadDelayUs)
        .def_prop_ro("num_workers", &kvc::NixlTransferAgent::getNumWorkers)
        .def_prop_ro("numa_node", &kvc::NixlTransferAgent::getNumaNode)
        .def_prop_ro("last_submitted_desc_count", &kvc::NixlTransferAgent::getLastSubmittedDescCount,
            "Test observability hook: descriptor count passed to postXferRequest by the most recent "
            "submit_transfer_requests call (single per-agent slot, not meaningful under concurrent submits).")
        // Direct peer copy. Every entry releases the GIL.
        .def_prop_ro("direct_peer_copy_enabled",
            [](kvc::NixlTransferAgent const& self)
            {
                nb::gil_scoped_release release;
                return self.isDirectPeerCopyEnabled();
            })
        .def_prop_ro(
            "direct_peer_copy_quiesced",
            [](kvc::NixlTransferAgent const& self)
            {
                nb::gil_scoped_release release;
                return self.isDirectPeerCopyQuiesced();
            },
            "Test observability hook: True when direct peer copy is off, or when the last quiesce or shutdown proved "
            "every direct copy complete.")
        .def("direct_peer_copy_quiesce", &kvc::NixlTransferAgent::quiesceDirectPeerCopy, nb::arg("timeout_ms"),
            nb::call_guard<nb::gil_scoped_release>())
        .def("direct_peer_copy_peer_ready", &kvc::NixlTransferAgent::isDirectPeerCopyPeerReady, nb::arg("name"),
            nb::call_guard<nb::gil_scoped_release>(),
            "Test observability hook: True when direct peer copy has mapped every region that the peer exports.")
        .def("direct_peer_copy_stats",
            [](kvc::NixlTransferAgent const& self)
            {
                kvc::direct::DirectPeerCopyStats stats;
                {
                    nb::gil_scoped_release release;
                    stats = self.getDirectPeerCopyStats();
                }
                nb::dict out;
                out["sm_kernel_submits"] = stats.smKernelSubmits;
                out["sm_kernel_bytes"] = stats.smKernelBytes;
                out["copy_engine_submits"] = stats.copyEngineSubmits;
                out["copy_engine_bytes"] = stats.copyEngineBytes;
                out["fallbacks"] = stats.fallbacks;
                out["import_failures"] = stats.importFailures;
                out["mapped_peers"] = stats.mappedPeers;
                out["mapped_bytes"] = stats.mappedBytes;
                out["pending_unmaps"] = stats.pendingUnmaps;
                return out;
            });
#endif

    // NOTE: MooncakeTransferAgent/MooncakeTransferStatus class bindings are intentionally
    // NOT registered here. Directly binding them would create a load-time dependency on
    // libtensorrt_llm_mooncake_wrapper.so (and transitively libtransfer_engine.so),
    // causing import to fail on machines without Mooncake installed.
    // Instead, use make_transfer_agent("mooncake", config) which loads the library lazily.

    // Factory function to create transfer agent by backend name (uses dynamic loading)
    m.def(
        "make_transfer_agent",
        [](std::string const& backend, kvc::BaseAgentConfig const& config) -> kvc::BaseTransferAgent*
        { return kvc::makeTransferAgent(backend, &config).release(); },
        nb::arg("backend"), nb::arg("config"), nb::rv_policy::take_ownership,
        "Create a transfer agent by backend name ('nixl' or 'mooncake'). Uses dynamic loading.");

    // Expose which backends are available
#ifdef ENABLE_NIXL
    m.attr("NIXL_ENABLED") = true;
#else
    m.attr("NIXL_ENABLED") = false;
#endif

#ifdef ENABLE_MOONCAKE
    m.attr("MOONCAKE_ENABLED") = true;
#else
    m.attr("MOONCAKE_ENABLED") = false;
#endif
}
