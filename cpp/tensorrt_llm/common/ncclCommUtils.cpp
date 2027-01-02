/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/common/nativeMemory.h"
#include "tensorrt_llm/common/ncclUtils.h"
#include "tensorrt_llm/common/opUtils.h"
#include "tensorrt_llm/common/tllmDataType.h"
#include "tensorrt_llm/runtime/ipcNvlsMemory.h"
#include "tensorrt_llm/runtime/utils/mpiTags.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"
#if ENABLE_MULTI_DEVICE
#include "tensorrt_llm/runtime/utils/pgUtils.h"
#endif

#include <cstdlib>
#include <iterator>
#include <mutex>
#include <sstream>
#include <thread>

TRTLLM_NAMESPACE_BEGIN

#if ENABLE_MULTI_DEVICE

std::unordered_map<tensorrt_llm::DataType, ncclDataType_t>* getDtypeMap()
{
    static std::unordered_map<tensorrt_llm::DataType, ncclDataType_t> dtypeMap = {
        {tensorrt_llm::DataType::kFLOAT, ncclFloat32},
        {tensorrt_llm::DataType::kHALF, ncclFloat16},
        {tensorrt_llm::DataType::kBF16, ncclBfloat16},
        {tensorrt_llm::DataType::kFP8, ncclInt8},
        {tensorrt_llm::DataType::kBOOL, ncclInt8},
        {tensorrt_llm::DataType::kINT32, ncclInt32},
        {tensorrt_llm::DataType::kINT64, ncclInt64},
        {tensorrt_llm::DataType::kUINT8, ncclUint8},
        {tensorrt_llm::DataType::kINT8, ncclInt8},
    };
    return &dtypeMap;
}

namespace
{

auto makeNcclComm()
{
    auto nativeMemory = std::make_shared<tensorrt_llm::common::NativeMemoryRecord>();
    std::shared_ptr<ncclComm_t> ncclComm(new ncclComm_t{},
        [nativeMemory](ncclComm_t* comm)
        {
            if (!comm)
            {
                return;
            }

            // STEP 1: Clean up resources and destroy NCCL communicator if it's valid
            if (*comm)
            {
                // Clean up all registered resources FIRST
                // The cleanupResources function uses a destruction guard to safely handle
                // static destruction order issues - it will return early if the singleton
                // is being destroyed (in which case the destructor handles cleanup proactively)
                tensorrt_llm::common::nccl_util::NcclCommResourceManager::getInstance().cleanupResources(*comm);

                // Now destroy the NCCL communicator
                ncclResult_t result = ncclCommDestroy(*comm);
                if (result != ncclSuccess)
                {
                    // Logging may fail during static destruction, so wrap in try-catch
                    try
                    {
                        TLLM_LOG_WARNING("ncclCommDestroy failed with error: %d", result);
                    }
                    catch (...)
                    {
                        // Ignore logging failures during static destruction
                    }
                }

                // Clear the communicator value before freeing the pointer
                *comm = nullptr;
            }

            // STEP 2: Always free the pointer memory (regardless of whether *comm was valid)
            delete comm;
            tensorrt_llm::common::recordNativeRelease(*nativeMemory);
        });
    return std::make_pair(std::move(ncclComm), std::move(nativeMemory));
}

// Get NCCL unique ID for a group of ranks.
ncclUniqueId getUniqueId(std::set<int> const& group)
{
    if (!useMPI())
    {
        auto const pg = pg_utils::get_world_pg();
        TLLM_CHECK_WITH_INFO(pg != nullptr, "Host process group is not initialized");
        pg_utils::PgHelper host(pg);
        ncclUniqueId id{};
        auto bytes = at::from_blob(&id, {sizeof(id)}, at::TensorOptions().dtype(at::kByte));
        int const root = *group.begin();
        int const tag = static_cast<int>(mpi::MpiTag::kNcclUniqueId);
        if (pg->getRank() == root)
        {
            NCCLCHECK_THROW(ncclGetUniqueId(&id));
            for (auto const rank : group)
            {
                if (rank != root)
                {
                    PGCHECK_THROW(host.send(bytes, rank, tag));
                }
            }
        }
        else
        {
            PGCHECK_THROW(host.recv(bytes, root, tag));
        }
        return id;
    }
    auto const rank = COMM_SESSION.getRank();
    TLLM_LOG_TRACE("%s start for rank %d", __PRETTY_FUNCTION__, rank);
    ncclUniqueId id;
    if (rank == *group.begin())
    {
        NCCLCHECK_THROW(ncclGetUniqueId(&id));
        for (auto it = std::next(std::begin(group), 1); it != group.end(); ++it)
        {
            COMM_SESSION.sendValue(id, *it, tensorrt_llm::mpi::MpiTag::kNcclUniqueId);
        }
    }
    else
    {
        COMM_SESSION.recvValue(id, *group.begin(), tensorrt_llm::mpi::MpiTag::kNcclUniqueId);
    }
    TLLM_LOG_TRACE("%s stop for rank %d", __PRETTY_FUNCTION__, rank);
    return id;
}
} // namespace

std::shared_ptr<ncclComm_t> getComm(std::set<int> const& group)
{
    return getComm(group, /*minCtas=*/0);
}

std::shared_ptr<ncclComm_t> getComm(std::set<int> const& group, int minCtas)
{
    auto const graphPolicy = common::getEnvNcclGraphPolicy();
    auto const hostPg = useMPI() ? nullptr : pg_utils::get_world_pg();
    TLLM_CHECK_WITH_INFO(useMPI() || hostPg != nullptr, "Host process group is not initialized");
    auto const rank = useMPI() ? COMM_SESSION.getRank() : hostPg->getRank();
    TLLM_LOG_TRACE("%s start for rank %d", __PRETTY_FUNCTION__, rank);
    static std::map<std::set<int>, std::map<int, std::shared_ptr<ncclComm_t>>> commMap;
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    std::ostringstream oss;
    int index = 0;
    for (auto const& rank : group)
    {
        if (index != 0)
        {
            oss << ",";
        }
        oss << rank;
        index++;
    }
    auto groupStr = oss.str();
    auto const groupEntry = commMap.find(group);
    if (groupEntry != commMap.end())
    {
        auto const hintEntry = groupEntry->second.find(minCtas);
        if (hintEntry != groupEntry->second.end())
        {
            TLLM_LOG_TRACE("NCCL comm for group(%s) is cached for rank %d", groupStr.c_str(), rank);
            return hintEntry->second;
        }
    }

    TLLM_LOG_TRACE("Init NCCL comm for group(%s) for rank %d", groupStr.c_str(), rank);
    // Finish every environment update before getUniqueId(): on the group root, ncclGetUniqueId() starts NCCL's
    // bootstrap thread, which reads the environment with getenv(), and a concurrent setenv() may reallocate
    // environ underneath it.
    tensorrt_llm::runtime::setNcclEnvDefaults();
    ncclUniqueId id = getUniqueId(group);
    int groupRank = 0;
    for (auto const& currentRank : group)
    {
        if (rank == currentRank)
            break;
        ++groupRank;
    }
    TLLM_CHECK(static_cast<size_t>(groupRank) < group.size());
    auto [ncclComm, nativeMemory] = makeNcclComm();
    auto const freeBefore = tensorrt_llm::common::currentDeviceFreeBytes();
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    if (minCtas > 0)
    {
        config.minCTAs = minCtas;
    }
    if (graphPolicy != common::NcclGraphPolicy::kNcclGraphMixing)
    {
        config.graphUsageMode = 1;
    }
    NCCLCHECK_THROW(ncclCommInitRankConfig(ncclComm.get(), group.size(), id, groupRank, &config));
    // With NCCL_RUNTIME_CONNECT=0 (set above) NCCL allocates its connection buffers here and reports no size.
    *nativeMemory = tensorrt_llm::common::recordNativeAllocationMeasured(
        tensorrt_llm::common::nativeMemoryLabels::kNcclCommunicators, freeBefore);
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
    if (common::nccl_util::isNcclWindowSupported())
    {
        std::vector<int> const ranks(group.begin(), group.end());
        if (useMPI())
        {
            common::nccl_util::registerHostCommunicator(*ncclComm, COMM_SESSION, ranks);
        }
        else
        {
            common::nccl_util::registerHostCommunicator(*ncclComm, hostPg, ranks);
        }
    }
#endif
    commMap[group].emplace(minCtas, ncclComm);
    TLLM_LOG_TRACE("%s stop for rank %d", __PRETTY_FUNCTION__, rank);
    return ncclComm;
}

namespace common::nccl_util
{
namespace
{
class GraphCommOwner
{
public:
    std::shared_ptr<ncclComm_t> const& resolve(std::shared_ptr<ncclComm_t> const& eagerComm, std::set<int> const& group,
        cudaStream_t stream, int64_t ownerId, int minCtas)
    {
        auto const key = std::make_pair(group, minCtas);
        auto const found = mCommunicators.find(key);
        if (found != mCommunicators.end())
        {
            return found->second;
        }
        cudaStreamCaptureStatus status;
        TLLM_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        TLLM_CHECK_WITH_INFO(status == cudaStreamCaptureStatusNone,
            "Graph communicator must be initialized by runner warmup before CUDA capture");
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 29, 0)
        int rank;
        NCCLCHECK_THROW(ncclCommUserRank(*eagerComm, &rank));
        auto [graphComm, nativeMemory] = makeNcclComm();
        auto const freeBefore = common::currentDeviceFreeBytes();
        ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
        config.splitShare = 0;
        config.graphUsageMode = 1;
        if (minCtas > 0)
        {
            config.minCTAs = minCtas;
        }
        NCCLCHECK_THROW(ncclCommSplit(*eagerComm, 0, rank, graphComm.get(), &config));
        *nativeMemory
            = common::recordNativeAllocationMeasured(common::nativeMemoryLabels::kNcclCommunicators, freeBefore);
        std::vector<int> const ranks(group.begin(), group.end());
        if (useMPI())
        {
            registerHostCommunicator(*graphComm, COMM_SESSION, ranks);
        }
        else
        {
            registerHostCommunicator(*graphComm, pg_utils::get_world_pg(), ranks);
        }
        auto const [it, inserted] = mCommunicators.emplace(key, std::move(graphComm));
        TLLM_LOG_INFO("NCCL graph owner %ld: independent comm %p from eager comm %p", ownerId,
            static_cast<void*>(*it->second), static_cast<void*>(*eagerComm));
        return it->second;
#else
        TLLM_THROW("Runner-owned NCCL graph communicators require NCCL 2.29 or newer");
#endif
    }

    void checkThread() const
    {
        TLLM_CHECK_WITH_INFO(mActiveScopes == 0 || mActiveThread == std::this_thread::get_id(),
            "A graph communicator owner cannot be active on multiple host threads");
    }

    void enterScope()
    {
        mActiveThread = std::this_thread::get_id();
        ++mActiveScopes;
    }

    void leaveScope()
    {
        --mActiveScopes;
    }

    std::vector<std::shared_ptr<ncclComm_t>> detachRetiredCommunicators()
    {
        TLLM_CHECK_WITH_INFO(mActiveScopes == 0, "Cannot release an active graph communicator owner");
        std::vector<std::shared_ptr<ncclComm_t>> retired;
        retired.reserve(mCommunicators.size());
        // Canonical rank-group order is independent of communicator addresses and
        // recapture history. Decide per group: retaining one group's tensors must
        // not make overlapping groups disagree about which communicator to destroy.
        for (auto it = mCommunicators.begin(); it != mCommunicators.end();)
        {
            auto const& comm = it->second;
            if (common::nccl_util::hostAllTrue(*comm, comm.use_count() == 1))
            {
                retired.push_back(std::move(it->second));
                it = mCommunicators.erase(it);
            }
            else
            {
                ++it;
            }
        }
        return retired;
    }

    std::vector<std::shared_ptr<ncclComm_t>> lease() const
    {
        std::vector<std::shared_ptr<ncclComm_t>> result;
        for (auto const& [group, comm] : mCommunicators)
        {
            result.push_back(comm);
        }
        return result;
    }

    bool empty() const
    {
        return mCommunicators.empty();
    }

private:
    std::map<std::pair<std::set<int>, int>, std::shared_ptr<ncclComm_t>> mCommunicators;
    int mActiveScopes = 0;
    std::thread::id mActiveThread;
};

struct GraphCommRegistry
{
    std::mutex mutex;
    std::map<int64_t, std::unique_ptr<GraphCommOwner>> owners;
    int64_t nextOwner = 0;
};

GraphCommRegistry& graphCommRegistry()
{
    // Only explicit, rank-consistent release may destroy graph communicators.
    // Process exit and Python GC need not run in the same order across ranks.
    static auto* registry = new GraphCommRegistry;
    return *registry;
}

enum class GraphCommScope
{
    kWarmup,
    kCapture
};
thread_local GraphCommScope sGraphCommScope = GraphCommScope::kWarmup;
thread_local std::vector<GraphCommScope> sGraphCommScopeStack;
thread_local GraphCommOwner* sGraphCommOwner = nullptr;
thread_local int sGraphProfilingDepth = 0;
thread_local int64_t sGraphCommOwnerId = -1;
thread_local std::vector<std::pair<int64_t, GraphCommOwner*>> sGraphCommOwnerStack;

} // namespace

int64_t createNcclGraphCommOwner()
{
    TLLM_CHECK_WITH_INFO(common::getEnvNcclGraphPolicy() == common::NcclGraphPolicy::kSplit,
        "Isolated NCCL graph communicators require TRTLLM_NCCL_GRAPH_POLICY=split");
    auto& registry = graphCommRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto const owner = ++registry.nextOwner;
    registry.owners.emplace(owner, std::make_unique<GraphCommOwner>());
    return owner;
}

void pushNcclGraphCommOwner(int64_t owner, GraphCommScope scope)
{
    auto& registry = graphCommRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto const it = registry.owners.find(owner);
    TLLM_CHECK_WITH_INFO(it != registry.owners.end(), "Unknown NCCL graph communicator owner");
    auto* next = it->second.get();
    next->checkThread();
    sGraphCommOwnerStack.emplace_back(sGraphCommOwnerId, sGraphCommOwner);
    next->enterScope();
    sGraphCommScopeStack.push_back(sGraphCommScope);
    sGraphCommScope = scope;
    sGraphCommOwner = next;
    sGraphCommOwnerId = owner;
}

void popNcclGraphCommOwner()
{
    auto& registry = graphCommRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    TLLM_CHECK_WITH_INFO(!sGraphCommOwnerStack.empty(), "Unbalanced NCCL graph communicator scope");
    sGraphCommScope = sGraphCommScopeStack.back();
    sGraphCommScopeStack.pop_back();
    sGraphCommOwner->leaveScope();
    auto const previous = sGraphCommOwnerStack.back();
    sGraphCommOwnerStack.pop_back();
    sGraphCommOwnerId = previous.first;
    sGraphCommOwner = previous.second;
}

std::shared_ptr<ncclComm_t> const& getExecutionComm(
    std::shared_ptr<ncclComm_t> const& eagerComm, std::set<int> const& group, cudaStream_t stream, int minCtas)
{
    if (!sGraphCommOwner || sGraphCommScope == GraphCommScope::kWarmup)
    {
        if (group.size() > 1 && common::getEnvNcclGraphPolicy() == common::NcclGraphPolicy::kSplit
            && sGraphProfilingDepth == 0)
        {
            cudaStreamCaptureStatus status;
            TLLM_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
            TLLM_CHECK_WITH_INFO(status == cudaStreamCaptureStatusNone,
                "NCCL capture under the split policy requires a prepared graph communicator owner and an active "
                "capture scope; "
                "wrap graph warmup, capture, and lifetime with NcclGraphCommunicators");
        }
        if (!sGraphCommOwner)
        {
            return eagerComm;
        }
    }
    if (sGraphCommScope == GraphCommScope::kCapture)
    {
        cudaStreamCaptureStatus status;
        TLLM_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        if (status == cudaStreamCaptureStatusNone)
        {
            return eagerComm;
        }
    }
    return sGraphCommOwner->resolve(eagerComm, group, stream, sGraphCommOwnerId, minCtas);
}

void pushNcclGraphProfiling()
{
    ++sGraphProfilingDepth;
}

void popNcclGraphProfiling()
{
    TLLM_CHECK_WITH_INFO(sGraphProfilingDepth > 0, "Unbalanced NCCL graph profiling scope");
    --sGraphProfilingDepth;
}

bool releaseNcclGraphCommOwner(int64_t owner)
{
    auto& registry = graphCommRegistry();
    std::vector<std::shared_ptr<ncclComm_t>> retired;
    bool released;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto const it = registry.owners.find(owner);
        TLLM_CHECK_WITH_INFO(it != registry.owners.end(), "Unknown NCCL graph communicator owner");
        retired = it->second->detachRetiredCommunicators();
        released = it->second->empty();
        if (released)
        {
            registry.owners.erase(it);
        }
    }
    // Destruction can call CUDA/NCCL and resource callbacks; keep it outside
    // the registry mutex and preserve the canonical group order explicitly.
    for (auto& comm : retired)
    {
        comm.reset();
    }
    if (!released)
    {
        TLLM_LOG_WARNING("NCCL graph owner %ld still has live window tensors; retaining their communicators", owner);
    }
    return released;
}

void pushNcclGraphWarmup(int64_t owner)
{
    pushNcclGraphCommOwner(owner, GraphCommScope::kWarmup);
}

void pushNcclGraphCapture(int64_t owner)
{
    pushNcclGraphCommOwner(owner, GraphCommScope::kCapture);
}

std::vector<std::shared_ptr<ncclComm_t>> leaseNcclGraphCommunicators(int64_t owner)
{
    auto& registry = graphCommRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto const it = registry.owners.find(owner);
    TLLM_CHECK_WITH_INFO(it != registry.owners.end(), "Unknown NCCL graph communicator owner");
    return it->second->lease();
}
} // namespace common::nccl_util

#endif // ENABLE_MULTI_DEVICE

void const* tensorrt_llm::common::op::getCommSessionHandle()
{
#if ENABLE_MULTI_DEVICE
    return &COMM_SESSION;
#else
    return nullptr;
#endif // ENABLE_MULTI_DEVICE
}

TRTLLM_NAMESPACE_END
