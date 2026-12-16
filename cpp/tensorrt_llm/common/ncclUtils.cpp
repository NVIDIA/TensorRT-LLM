/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "tensorrt_llm/common/ncclUtils.h"

#if ENABLE_MULTI_DEVICE

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/common/nvmlWrapper.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"
#include "tensorrt_llm/runtime/utils/pgUtils.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

namespace
{

// RAII guard for ncclMemAlloc. Frees the pointer on destruction, logging a warning on failure.
struct NcclMemGuard
{
    void* ptr{nullptr};

    explicit NcclMemGuard(void* p) noexcept
        : ptr(p)
    {
    }

    ~NcclMemGuard()
    {
        if (ptr)
        {
            TLLM_NCCL_CHECK_WARN(ncclMemFree(ptr));
        }
    }

    void* release() noexcept
    {
        void* p = ptr;
        ptr = nullptr;
        return p;
    }

    NcclMemGuard(NcclMemGuard const&) = delete;
    NcclMemGuard& operator=(NcclMemGuard const&) = delete;
};

} // namespace

TRTLLM_NAMESPACE_BEGIN

namespace common::nccl_util
{

void NcclCommResourceManager::registerHostCommunicator(ncclComm_t comm, HostCommunicator hostComm, bool windowSupported)
{
    std::lock_guard<std::mutex> lock(mMutex);
    mHostCommunicators.insert_or_assign(comm, HostCommRecord{std::move(hostComm), windowSupported});
}

NcclCommResourceManager::CommCountFunc NcclCommResourceManager::getCommCountFunc() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mCommCountFunc;
}

NcclCommResourceManager::CommCuDeviceFunc NcclCommResourceManager::getCommCuDeviceFunc() const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mCommCuDeviceFunc;
}

bool NcclCommResourceManager::isCommWindowSupported(ncclComm_t comm) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto const it = mHostCommunicators.find(comm);
    return it == mHostCommunicators.end() || it->second.windowSupported;
}

NcclCommResourceManager::HostCommunicator NcclCommResourceManager::lookupHostCommunicator(ncclComm_t comm) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto const it = mHostCommunicators.find(comm);
    TLLM_CHECK_WITH_INFO(it != mHostCommunicators.end(), "Matching host consensus communicator is missing");
    return it->second.hostComm;
}

namespace
{

bool mpiAllTrue(
    MPI_Comm comm, std::vector<int> const& ranks, bool localOk, mpi::MpiTag tag = mpi::MpiTag::kNcclWindowAllocation)
{
    mpi::MpiComm const hostMpi(comm, false);
    int value = localOk;
    if (tag == mpi::MpiTag::kNcclWindowAllocation && ranks.size() == static_cast<size_t>(hostMpi.getSize()))
    {
        int allOk = 0;
        hostMpi.allreduce(&value, &allOk, 1, mpi::MpiType::kINT32, mpi::MpiOp::MIN);
        return allOk != 0;
    }
    auto const root = *std::min_element(ranks.begin(), ranks.end());
    // Only subgroup members participate; no communicator is created during capture.
    if (hostMpi.getRank() != root)
    {
        hostMpi.sendValue(value, root, tag);
        hostMpi.recvValue(value, root, tag);
        return value != 0;
    }
    for (auto const rank : ranks)
    {
        if (rank == root)
        {
            continue;
        }
        int peerOk = 0;
        hostMpi.recvValue(peerOk, rank, tag);
        value = std::min(value, peerOk);
    }
    for (auto const rank : ranks)
    {
        if (rank != root)
        {
            hostMpi.sendValue(value, rank, tag);
        }
    }
    return value != 0;
}

bool pgAllTrue(c10::intrusive_ptr<c10d::ProcessGroup> const& pg, std::vector<int> const& ranks, bool localOk,
    mpi::MpiTag tagEnum = mpi::MpiTag::kNcclWindowAllocation)
{
    int value = localOk;
    pg_utils::PgHelper hostPg(pg);
    if (tagEnum == mpi::MpiTag::kNcclWindowAllocation && ranks.size() == static_cast<size_t>(pg->getSize()))
    {
        PGCHECK_THROW(hostPg.allreduce(&value, {c10d::ReduceOp::MIN}));
        return value != 0;
    }
    // Only subgroup members participate; no process group is created during capture.
    auto const root = *std::min_element(ranks.begin(), ranks.end());
    int const tag = static_cast<int>(tagEnum);
    if (pg->getRank() != root)
    {
        PGCHECK_THROW(hostPg.send(&value, root, tag));
        PGCHECK_THROW(hostPg.recv(&value, root, tag));
        return value != 0;
    }
    for (auto const rank : ranks)
    {
        if (rank == root)
        {
            continue;
        }
        int peerOk = 0;
        PGCHECK_THROW(hostPg.recv(&peerOk, rank, tag));
        value = std::min(value, peerOk);
    }
    for (auto const rank : ranks)
    {
        if (rank != root)
        {
            PGCHECK_THROW(hostPg.send(&value, rank, tag));
        }
    }
    return value != 0;
}

template <typename AllTrueFn>
int validateCommMembershipCollectively(ncclComm_t comm, int size, int rank, char const* localExtraError,
    ncclResult_t (*commCountFunc)(ncclComm_t const, int*), ncclResult_t (*commCuDeviceFunc)(ncclComm_t const, int*),
    AllTrueFn&& allTrue)
{
    TLLM_CHECK_WITH_INFO(comm != nullptr, "NCCL communicator cannot be null");
    int ncclSize = 0;
    int ncclRank = 0;
    int commDevice = -1;
    ncclResult_t const countErr = commCountFunc(comm, &ncclSize);
    ncclResult_t const rankErr = (countErr == ncclSuccess) ? ncclCommUserRank(comm, &ncclRank) : ncclSuccess;
    ncclResult_t const devErr
        = (countErr == ncclSuccess && rankErr == ncclSuccess) ? commCuDeviceFunc(comm, &commDevice) : ncclSuccess;
    bool const localReady = (countErr == ncclSuccess && rankErr == ncclSuccess && devErr == ncclSuccess
        && commDevice >= 0 && size == ncclSize && rank == ncclRank && localExtraError == nullptr);
    bool const allMembersReady = allTrue(localReady);
    if (!allMembersReady)
    {
        TLLM_NCCL_CHECK(countErr);
        TLLM_NCCL_CHECK(rankErr);
        TLLM_NCCL_CHECK(devErr);
        TLLM_CHECK_WITH_INFO(commDevice >= 0, "NCCL communicator reported an invalid CUDA device index");
        TLLM_CHECK_WITH_INFO(size == ncclSize && rank == ncclRank,
            "Host consensus communicator must match the NCCL communicator's size and rank order");
        if (localExtraError != nullptr)
        {
            TLLM_THROW("%s", localExtraError);
        }
        TLLM_THROW("NCCL communicator registration failed on a peer rank; communicator is unusable");
    }
    return commDevice;
}

} // namespace

void registerHostCommunicator(ncclComm_t comm, MPI_Comm hostComm, std::vector<int> const& ranks)
{
    TLLM_CHECK_WITH_INFO(hostComm != MPI_COMM_NULL, "Host MPI communicator cannot be null");
    int rank = 0;
    MPICHECK(MPI_Comm_rank(hostComm, &rank));
    auto const it = std::find(ranks.begin(), ranks.end(), rank);
    TLLM_CHECK_WITH_INFO(it != ranks.end(), "Current rank is not in the host subgroup");
    auto& manager = NcclCommResourceManager::getInstance();
    auto const registrationAllTrue
        = [&](bool localOk) { return mpiAllTrue(hostComm, ranks, localOk, mpi::MpiTag::kNcclWindowRegistration); };
    int const commDevice = validateCommMembershipCollectively(comm, static_cast<int>(ranks.size()),
        static_cast<int>(std::distance(ranks.begin(), it)), /*localExtraError=*/nullptr, manager.getCommCountFunc(),
        manager.getCommCuDeviceFunc(), registrationAllTrue);

    bool localWindowOk = isNcclWindowSupported();
    bool windowSupported = localWindowOk;
    if (ranks.size() > 1)
    {
        std::vector<int> sortedRanks(ranks.begin(), ranks.end());
        std::sort(sortedRanks.begin(), sortedRanks.end());
        MPI_Group hostGroup = MPI_GROUP_NULL;
        MPI_Group subGroup = MPI_GROUP_NULL;
        MPI_Comm subComm = MPI_COMM_NULL;
        MPI_Comm localSubComm = MPI_COMM_NULL;
        MPICHECK(MPI_Comm_group(hostComm, &hostGroup));
        MPICHECK(MPI_Group_incl(hostGroup, static_cast<int>(sortedRanks.size()), sortedRanks.data(), &subGroup));
        MPICHECK(MPI_Group_free(&hostGroup));
        MPICHECK(MPI_Comm_create_group(
            hostComm, subGroup, static_cast<int>(mpi::MpiTag::kNcclWindowRegistration), &subComm));
        MPICHECK(MPI_Group_free(&subGroup));
        int subRank = 0;
        MPICHECK(MPI_Comm_rank(subComm, &subRank));
        MPICHECK(MPI_Comm_split_type(subComm, MPI_COMM_TYPE_SHARED, subRank, MPI_INFO_NULL, &localSubComm));

        int localSize = 1;
        MPICHECK(MPI_Comm_size(localSubComm, &localSize));
        if (localSize > 1)
        {
            auto& allocator = NCCLWindowAllocator::getInstance();
            auto const myInfo = allocator.queryLocalDeviceInfo(comm, commDevice);
            std::vector<NCCLWindowAllocator::PeerDeviceInfo> localPeers(static_cast<size_t>(localSize));
            MPICHECK(MPI_Allgather(&myInfo, static_cast<int>(sizeof(myInfo)), MPI_BYTE, localPeers.data(),
                static_cast<int>(sizeof(myInfo)), MPI_BYTE, localSubComm));
            localWindowOk = localWindowOk && allocator.checkLocalPeersP2p(comm, commDevice, myInfo, localPeers);
        }
        MPICHECK(MPI_Comm_free(&localSubComm));
        MPICHECK(MPI_Comm_free(&subComm));
        windowSupported = registrationAllTrue(localWindowOk);
        if (localWindowOk && !windowSupported)
        {
            TLLM_LOG_WARNING(
                "[NCCLUtil] Disabling NCCL symmetric window registration for comm %p because a peer rank lacks "
                "support.",
                static_cast<void*>(comm));
        }
    }
    manager.registerHostCommunicator(comm, NcclCommResourceManager::MpiHostGroup{hostComm, ranks}, windowSupported);
}

void registerHostCommunicator(ncclComm_t comm, c10::intrusive_ptr<c10d::ProcessGroup> const& hostComm,
    std::vector<int> ranks, std::vector<int> localRanks)
{
    TLLM_CHECK_WITH_INFO(hostComm != nullptr, "Host process group cannot be null");
    TLLM_CHECK_WITH_INFO(
        hostComm->getBackend(c10::DeviceType::CPU) != nullptr, "Host consensus requires a CPU process-group backend");
    if (ranks.empty())
    {
        ranks.resize(hostComm->getSize());
        std::iota(ranks.begin(), ranks.end(), 0);
    }
    auto const myRank = hostComm->getRank();
    auto const it = std::find(ranks.begin(), ranks.end(), myRank);
    TLLM_CHECK_WITH_INFO(it != ranks.end(), "Current rank is not in the host subgroup");
    int const rank = static_cast<int>(std::distance(ranks.begin(), it));
    int const size = static_cast<int>(ranks.size());
    std::vector<int> memberLocalRanks;
    memberLocalRanks.reserve(localRanks.size());
    for (int const localRank : localRanks)
    {
        if (std::find(ranks.begin(), ranks.end(), localRank) != ranks.end())
        {
            memberLocalRanks.push_back(localRank);
        }
    }
    std::sort(memberLocalRanks.begin(), memberLocalRanks.end());
    memberLocalRanks.erase(std::unique(memberLocalRanks.begin(), memberLocalRanks.end()), memberLocalRanks.end());
    if (size <= 1 && memberLocalRanks.empty())
    {
        memberLocalRanks = {myRank};
    }
    localRanks = std::move(memberLocalRanks);
    char const* const localRanksError
        = (!localRanks.empty() && std::binary_search(localRanks.begin(), localRanks.end(), myRank))
        ? nullptr
        : "ProcessGroup host registration requires authoritative localRanks containing the current rank";

    auto& manager = NcclCommResourceManager::getInstance();
    auto const registrationAllTrue
        = [&](bool localOk) { return pgAllTrue(hostComm, ranks, localOk, mpi::MpiTag::kNcclWindowRegistration); };
    int const commDevice = validateCommMembershipCollectively(comm, size, rank, localRanksError,
        manager.getCommCountFunc(), manager.getCommCuDeviceFunc(), registrationAllTrue);

    bool localWindowOk = isNcclWindowSupported();
    bool windowSupported = localWindowOk;
    if (size > 1)
    {
        if (localRanks.size() > 1)
        {
            auto& allocator = NCCLWindowAllocator::getInstance();
            auto myInfo = allocator.queryLocalDeviceInfo(comm, commDevice);
            std::vector<NCCLWindowAllocator::PeerDeviceInfo> localPeers(localRanks.size());
            pg_utils::PgHelper hostPg(hostComm);
            constexpr auto elemSize = static_cast<int64_t>(sizeof(NCCLWindowAllocator::PeerDeviceInfo));
            auto const totalSize = static_cast<int64_t>(localPeers.size()) * elemSize;
            auto const byteOptions = at::TensorOptions().dtype(at::kByte);
            int const root = localRanks.front();
            int const tag = static_cast<int>(mpi::MpiTag::kNcclWindowPeerDiscovery);
            auto allTensor = at::from_blob(localPeers.data(), {totalSize}, byteOptions);
            if (myRank != root)
            {
                auto sendTensor = at::from_blob(&myInfo, {elemSize}, byteOptions);
                PGCHECK_THROW(hostPg.send(sendTensor, root, tag));
                PGCHECK_THROW(hostPg.recv(allTensor, root, tag));
            }
            else
            {
                localPeers[0] = myInfo;
                for (size_t idx = 1; idx < localRanks.size(); ++idx)
                {
                    auto peerTensor = at::from_blob(&localPeers[idx], {elemSize}, byteOptions);
                    PGCHECK_THROW(hostPg.recv(peerTensor, localRanks[idx], tag));
                }
                for (size_t idx = 1; idx < localRanks.size(); ++idx)
                {
                    PGCHECK_THROW(hostPg.send(allTensor, localRanks[idx], tag));
                }
            }
            localWindowOk = localWindowOk && allocator.checkLocalPeersP2p(comm, commDevice, myInfo, localPeers);
        }
        windowSupported = registrationAllTrue(localWindowOk);
        if (localWindowOk && !windowSupported)
        {
            TLLM_LOG_WARNING(
                "[NCCLUtil] Disabling NCCL symmetric window registration for comm %p because a peer rank lacks "
                "support.",
                static_cast<void*>(comm));
        }
    }
    manager.registerHostCommunicator(comm,
        NcclCommResourceManager::PgHostGroup{c10::weak_intrusive_ptr<c10d::ProcessGroup>(hostComm), std::move(ranks)},
        windowSupported);
}

bool hostAllTrue(ncclComm_t comm, bool localOk)
{
    auto const host = NcclCommResourceManager::getInstance().lookupHostCommunicator(comm);
    if (auto const* mpiGroup = std::get_if<NcclCommResourceManager::MpiHostGroup>(&host))
    {
        return mpiAllTrue(mpiGroup->comm, mpiGroup->ranks, localOk);
    }
    auto const& pgGroup = std::get<NcclCommResourceManager::PgHostGroup>(host);
    auto const pg = pgGroup.comm.lock();
    TLLM_CHECK_WITH_INFO(pg != nullptr, "Matching host consensus communicator has expired");
    return pgAllTrue(pg, pgGroup.ranks, localOk);
}

namespace
{

#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
constexpr int kNcclWindowMinRuntimeVersion = NCCL_VERSION(2, 28, 0);
constexpr int kNcclGb10WindowFixedVersion = NCCL_VERSION(2, 30, 4);
constexpr int kGb10SmVersion = 121;

bool isGb10Platform(int smVersion, bool isIntegrated)
{
    return smVersion == kGb10SmVersion && isIntegrated;
}
#endif

bool queryNcclWindowSupported()
{
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
    int version = 0;
    if (ncclGetVersion(&version) != ncclSuccess)
    {
        TLLM_LOG_WARNING("[NCCLUtil] Failed to query NCCL runtime version; falling back to regular tensors.");
        return false;
    }

    if (version < kNcclWindowMinRuntimeVersion)
    {
        TLLM_LOG_WARNING(
            "[NCCLUtil] NCCL runtime version %d.%d.%d does not support window buffers; falling back to regular "
            "tensors.",
            version / 10000, (version % 10000) / 100, version % 100);
        return false;
    }

    if (version >= kNcclGb10WindowFixedVersion)
    {
        return true;
    }

    int device = -1;
    cudaError_t const deviceErr = cudaGetDevice(&device);
    if (deviceErr != cudaSuccess)
    {
        TLLM_LOG_WARNING(
            "[NCCLUtil] Failed to query the current CUDA device while checking NCCL window support: %s; "
            "falling back to regular tensors.",
            cudaGetErrorString(deviceErr));
        return false;
    }

    int isIntegrated = 0;
    cudaError_t const integratedErr = cudaDeviceGetAttribute(&isIntegrated, cudaDevAttrIntegrated, device);
    if (integratedErr != cudaSuccess)
    {
        TLLM_LOG_WARNING(
            "[NCCLUtil] Failed to query CUDA integrated-device attribute for device %d while checking NCCL window "
            "support: %s; falling back to regular tensors.",
            device, cudaGetErrorString(integratedErr));
        return false;
    }

    int smVersion = -1;
    try
    {
        smVersion = tensorrt_llm::common::getSMVersion();
    }
    catch (std::exception const& e)
    {
        TLLM_LOG_WARNING(
            "[NCCLUtil] Failed to query CUDA SM version while checking NCCL window support: %s; falling back "
            "to regular tensors.",
            e.what());
        return false;
    }

    bool const supported = !isGb10Platform(smVersion, isIntegrated != 0);
    if (!supported)
    {
        TLLM_LOG_WARNING(
            "[NCCLUtil] Disabling NCCL window buffers on integrated SM %d with NCCL runtime version %d.%d.%d; "
            "GB10 requires NCCL 2.30.4 or newer for symmetric window registration.",
            smVersion, version / 10000, (version % 10000) / 100, version % 100);
    }
    return supported;
#else
    return false;
#endif
}

} // namespace

bool isNcclWindowSupportedForPlatform(int smVersion, bool isIntegrated, int ncclRuntimeVersion)
{
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
    if (ncclRuntimeVersion < kNcclWindowMinRuntimeVersion)
    {
        return false;
    }

    return !(ncclRuntimeVersion < kNcclGb10WindowFixedVersion && isGb10Platform(smVersion, isIntegrated));
#else
    (void) smVersion;
    (void) isIntegrated;
    (void) ncclRuntimeVersion;
    return false;
#endif
}

bool isNcclWindowSupported()
{
    static std::once_flag supportCheckFlag;
    static bool windowBuffersSupported = false;
    std::call_once(supportCheckFlag, []() { windowBuffersSupported = queryNcclWindowSupported(); });
    return windowBuffersSupported;
}

bool isNcclWindowRegistrationCaptureSupported()
{
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
    int runtimeVersion = 0;
    return ncclGetVersion(&runtimeVersion) == ncclSuccess && runtimeVersion >= NCCL_VERSION(2, 30, 7);
#else
    return false;
#endif
}

//==============================================================================
// NcclCommResourceManager Implementation
//==============================================================================

NcclCommResourceManager& NcclCommResourceManager::getInstance() noexcept
{
    static NcclCommResourceManager instance;
    return instance;
}

NcclCommResourceManager::~NcclCommResourceManager()
{
    // Mark that we're in destruction to prevent cleanup attempts from deleters
    // that may run during static destruction
    mIsDestroying.store(true, std::memory_order_release);

    // Proactively clean up all resources before destruction
    // This ensures cleanup happens in a controlled manner before static destruction
    std::vector<std::pair<ncclComm_t, std::vector<ResourceEntry>>> allResources;

    {
        std::lock_guard<std::mutex> lock(mMutex);
        // Move all resources out of the map
        allResources.reserve(mCommResources.size());
        for (auto& [comm, resources] : mCommResources)
        {
            allResources.emplace_back(comm, std::move(resources));
        }
        mCommResources.clear();
    }

    // Clean up all resources outside the lock
    // Note: We don't call ncclCommDestroy here - that's the responsibility
    // of the shared_ptr deleter. We just clean up registered resources.
    for (auto& [comm, resources] : allResources)
    {
        for (auto& [cleanup, name] : resources)
        {
            try
            {
                cleanup();
            }
            catch (...)
            {
                // Ignore exceptions during destruction
            }
        }
    }
}

void NcclCommResourceManager::registerResource(ncclComm_t comm, ResourceCleanupFunc cleanup, char const* debugName)
{
    if (!comm)
    {
        TLLM_LOG_WARNING("[NCCLUtil] Attempted to register resource for null NCCL comm");
        return;
    }

    std::lock_guard<std::mutex> lock(mMutex);
    auto& resources = mCommResources[comm];
    resources.emplace_back(std::move(cleanup), debugName ? debugName : "unnamed");

    TLLM_LOG_TRACE("[NCCLUtil] Registered resource '%s' for NCCL comm %p (total: %zu)",
        debugName ? debugName : "unnamed", static_cast<void*>(comm), resources.size());
}

void NcclCommResourceManager::cleanupResources(ncclComm_t comm) noexcept
{
    if (!comm)
    {
        return;
    }

    // Check if we're in the process of being destroyed
    // If so, skip cleanup - the destructor will handle it proactively
    if (mIsDestroying.load(std::memory_order_acquire))
    {
        return;
    }

    std::vector<ResourceEntry> resourcesToClean;

    {
        // During static destruction, mutex and logging may not be safe.
        // Use try-catch to handle any issues gracefully.
        try
        {
            std::lock_guard<std::mutex> lock(mMutex);

            // Double-check after acquiring lock (destruction may have started)
            if (mIsDestroying.load(std::memory_order_acquire))
            {
                return;
            }

            mHostCommunicators.erase(comm);

            auto it = mCommResources.find(comm);
            if (it == mCommResources.end())
            {
                // Nothing registered for this comm, nothing to clean up
                return;
            }

            // Move resources out (preserves order) and remove from map
            resourcesToClean = std::move(it->second);
            mCommResources.erase(it);

            // Logging may fail during static destruction, so wrap in try-catch
            try
            {
                TLLM_LOG_TRACE("[NCCLUtil] Cleaning up %zu resources for NCCL comm %p", resourcesToClean.size(),
                    static_cast<void*>(comm));
            }
            catch (...)
            {
                // Ignore logging failures during static destruction
            }
        }
        catch (...)
        {
            // If mutex access fails during static destruction, just return.
            // This prevents segfaults when the singleton is being destroyed.
            return;
        }
    }

    // Clean up outside the lock to avoid deadlocks if cleanup functions try to access the manager
    // Order is preserved: resources are cleaned up in registration order
    for (auto& [cleanup, name] : resourcesToClean)
    {
        try
        {
            // Logging may fail during static destruction, so wrap in try-catch
            try
            {
                TLLM_LOG_TRACE(
                    "[NCCLUtil] Cleaning up resource '%s' for NCCL comm %p", name.c_str(), static_cast<void*>(comm));
            }
            catch (...)
            {
                // Ignore logging failures during static destruction
            }
            cleanup();
        }
        catch (std::exception const& e)
        {
            try
            {
                TLLM_LOG_ERROR("[NCCLUtil] Exception during cleanup of resource '%s' for NCCL comm %p: %s",
                    name.c_str(), static_cast<void*>(comm), e.what());
            }
            catch (...)
            {
                // Ignore logging failures during static destruction
            }
        }
        catch (...)
        {
            try
            {
                TLLM_LOG_ERROR("[NCCLUtil] Unknown exception during cleanup of resource '%s' for NCCL comm %p",
                    name.c_str(), static_cast<void*>(comm));
            }
            catch (...)
            {
                // Ignore logging failures during static destruction
            }
        }
    }
}

bool NcclCommResourceManager::hasResources(ncclComm_t comm) const noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mCommResources.find(comm) != mCommResources.end();
}

size_t NcclCommResourceManager::getResourceCount(ncclComm_t comm) const noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto it = mCommResources.find(comm);
    return it != mCommResources.end() ? it->second.size() : 0;
}

//==============================================================================
// NCCLWindowAllocator Implementation
//==============================================================================

#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)

namespace
{
thread_local std::optional<uint64_t> gGraphPoolOwner;
thread_local bool gWindowAllocationSuppressed = false;
} // namespace

NCCLWindowAllocator& NCCLWindowAllocator::getInstance()
{
    static NCCLWindowAllocator instance;
    return instance;
}

NCCLWindowAllocator::TensorLeaseScopeKey NCCLWindowAllocator::getTensorLeaseScopeKey(int device)
{
    return {device, std::this_thread::get_id()};
}

void NCCLWindowAllocator::setGraphPoolOwner(int64_t owner)
{
    TLLM_CHECK_WITH_INFO(owner >= -1, "NCCL window pool owner must be -1 (eager) or non-negative");
    gGraphPoolOwner = owner < 0 ? std::nullopt : std::optional<uint64_t>{static_cast<uint64_t>(owner)};
}

bool NCCLWindowAllocator::setWindowAllocationSuppressed(bool suppressed)
{
    return std::exchange(gWindowAllocationSuppressed, suppressed);
}

void NCCLWindowAllocator::releaseGraphPoolOwner(int64_t owner)
{
    TLLM_CHECK_WITH_INFO(owner >= 0, "NCCL window graph-pool owner must be non-negative");
    auto const graphPoolOwner = static_cast<uint64_t>(owner);
    std::lock_guard<std::mutex> lock(mMutex);
    for (auto& [comm, buffers] : mBufferPool)
    {
        for (auto& entry : buffers)
        {
            if (entry.graphPoolOwner != graphPoolOwner)
            {
                continue;
            }
            if (entry.inUse)
            {
                TLLM_LOG_WARNING(
                    "[NCCLUtil] Deferring release of graph-pool owner %llu for in-use buffer %p on comm %p",
                    graphPoolOwner, entry.buffer.ptr, static_cast<void*>(comm));
                assertLifecycleWarning();
                entry.releaseOwnerWhenUnused = true;
            }
            else
            {
                entry.graphPoolOwner.reset();
                entry.releaseOwnerWhenUnused = false;
            }
        }
    }
}

bool NCCLWindowAllocator::markFallbackWarningLogged(ncclComm_t comm, FallbackWarning warning)
{
    std::lock_guard<std::mutex> lock(mMutex);
    registerBufferCleanup(comm);
    return markFallbackWarningLoggedLocked(comm, warning);
}

bool NCCLWindowAllocator::markFallbackWarningLoggedLocked(ncclComm_t comm, FallbackWarning warning)
{
    auto& loggedWarnings = mLoggedFallbackWarnings[comm];
    auto const warningBit = static_cast<uint8_t>(warning);
    bool const firstOccurrence = (loggedWarnings & warningBit) == 0U;
    loggedWarnings |= warningBit;
    return firstOccurrence;
}

NCCLWindowBuffer NCCLWindowAllocator::requestBuffer(ncclComm_t comm, size_t size, cudaStream_t stream)
{
    if (!isNcclWindowSupported())
    {
        return NCCLWindowBuffer();
    }
    if (gWindowAllocationSuppressed)
    {
        TLLM_LOG_TRACE("[NCCLUtil] NCCL window allocation suppressed on this thread for comm %p (requested: %zu)",
            static_cast<void*>(comm), size);
        return NCCLWindowBuffer();
    }
    TLLM_CHECK_WITH_INFO(comm != nullptr, "NCCL communicator cannot be null");
    TLLM_CHECK_WITH_INFO(size > 0, "Buffer size must be greater than 0");

    if (!NcclCommResourceManager::getInstance().isCommWindowSupported(comm))
    {
        return NCCLWindowBuffer();
    }

    // Recorded whatever the outcome below: every rank makes this request.
    mBufferRequested.store(true, std::memory_order_relaxed);

    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    auto const captureError = cudaStreamIsCapturing(stream, &captureStatus);
    if (clearCudaErrorIfCaptureQueryFailed(captureError))
    {
        // Registration is unsafe when capture state is unknown, so preserve the recoverable
        // unregistered fallback for overlapping captures and other query failures.
        if (markFallbackWarningLogged(comm, FallbackWarning::kCaptureStateUnknown))
        {
            TLLM_LOG_WARNING(
                "[NCCLUtil] Failed to query CUDA graph capture state on comm %p: %s. Falling back to an "
                "unregistered buffer; use thread-local capture or serialize global captures across threads.",
                static_cast<void*>(comm), cudaGetErrorString(captureError));
            assertLifecycleWarning();
        }
        else
        {
            TLLM_LOG_DEBUG(
                "[NCCLUtil] Repeated CUDA graph capture-state query failure on comm %p; using an unregistered buffer.",
                static_cast<void*>(comm));
        }
        return NCCLWindowBuffer();
    }
    bool const isCapturing = captureStatus != cudaStreamCaptureStatusNone;
    if (isCapturing && !gGraphPoolOwner.has_value())
    {
        if (markFallbackWarningLogged(comm, FallbackWarning::kCaptureWithoutOwner))
        {
            TLLM_LOG_WARNING(
                "[NCCLUtil] NCCL symmetric window requested during CUDA graph capture on comm %p without a PyTorch "
                "graph-pool owner. Refusing unsafe window reuse and falling back to an unregistered buffer; wrap "
                "this capture with nccl_window_graph_capture or nccl_window_graph_owner.",
                static_cast<void*>(comm));
            assertLifecycleWarning();
        }
        else
        {
            TLLM_LOG_DEBUG(
                "[NCCLUtil] Repeated CUDA graph capture without a graph-pool owner on comm %p; using an "
                "unregistered buffer.",
                static_cast<void*>(comm));
        }
        return NCCLWindowBuffer();
    }
    uint64_t const graphOwner = gGraphPoolOwner.value_or(0);

    std::lock_guard<std::mutex> lock(mMutex);

    // Register cleanup callback for this communicator if not already registered
    // This is cheap even if no buffers exist yet - cleanup will just return early
    registerBufferCleanup(comm);

    // Check if we have an eligible buffer of at least the requested size for this communicator
    // Use best-fit: find the smallest eligible buffer that's >= requested size
    auto& commBuffers = mBufferPool[comm];
    auto findBestFit = [&](std::optional<uint64_t> const& graphPoolOwner)
    {
        auto bestFit = commBuffers.end();
        size_t bestFitSize = std::numeric_limits<size_t>::max();
        for (auto it = commBuffers.begin(); it != commBuffers.end(); ++it)
        {
            bool const streamEligible
                = it->reusableOnAnyStream || (it->reusableStream.has_value() && *it->reusableStream == stream);
            if (!it->inUse && streamEligible && it->graphPoolOwner == graphPoolOwner && it->buffer.size >= size
                && it->buffer.size < bestFitSize)
            {
                bestFit = it;
                bestFitSize = it->buffer.size;
            }
        }
        return bestFit;
    };

    // A breakable capture keeps its owner installed across eager segments. Only capturing requests
    // use that owner; eager requests intentionally remain in the unowned pool.
    // Captures first reuse their pool's buffers, then may claim a free eager buffer.
    auto bestFit = isCapturing ? findBestFit(graphOwner) : findBestFit(std::nullopt);
    if (bestFit == commBuffers.end() && isCapturing)
    {
        bestFit = findBestFit(std::nullopt);
        if (bestFit != commBuffers.end())
        {
            bestFit->graphPoolOwner = graphOwner;
        }
    }

    if (bestFit != commBuffers.end())
    {
        setInUseLocked(*bestFit, true);
        bestFit->reusableOnAnyStream = false;
        bestFit->reusableStream.reset();
        bestFit->releaseEpoch = 0;
        bestFit->buffer.leaseId = mNextLeaseId++;
        TLLM_LOG_TRACE(
            "[NCCLUtil] Reusing NCCL window buffer for comm %p: handle=%d, ptr=%p, size=%zu (requested: %zu)",
            static_cast<void*>(comm), bestFit->buffer.handle, bestFit->buffer.ptr, bestFit->buffer.size, size);
        return bestFit->buffer;
    }

    // If a previous allocateAndRegisterBuffer call collectively failed for this comm at a size
    // no larger than this request, do not retry the known-failing new allocation path. Smaller
    // requests and already-pooled buffers can still use NCCL windows. During capture, this
    // known resource failure also uses plain NCCL without reporting a lifecycle violation.
    auto const failureIt = mMinSymmetricFailureSize.find(comm);
    if (failureIt != mMinSymmetricFailureSize.end() && size >= failureIt->second)
    {
        TLLM_LOG_DEBUG("[NCCLUtil] Skipping NCCL window allocation for comm %p, size=%zu; known failure threshold=%zu",
            static_cast<void*>(comm), size, failureIt->second);
        return NCCLWindowBuffer();
    }

    // Older NCCL runtimes require an existing dedicated/eager buffer during capture. Successful production capture
    // lifecycles, window requests, tensor-scope exits, and explicit graph-owner releases execute in identical SPMD
    // order. Failure and destructor paths abandon or quarantine their buffers instead of changing eligibility.
    // Cross-stream reuse is enabled only at an explicit device-synchronization boundary. Together,
    // these rules keep best-fit selection rank-symmetric: GC timing cannot change pool
    // history, and an NCCL symmetric collective never mixes window-backed and plain pointers.
    if (isCapturing && !mCaptureRegistrationSupported)
    {
        if (markFallbackWarningLoggedLocked(comm, FallbackWarning::kNoEligibleCaptureBuffer))
        {
            TLLM_LOG_WARNING(
                "[NCCLUtil] No eligible NCCL window buffer for capture owner %llu on comm %p (requested: %zu); "
                "falling back to an unregistered buffer. Preallocate this window size eagerly before capture.",
                graphOwner, static_cast<void*>(comm), size);
            assertLifecycleWarning();
        }
        else
        {
            TLLM_LOG_DEBUG(
                "[NCCLUtil] Repeated capture request without an eligible NCCL window buffer for owner %llu on comm "
                "%p (requested: %zu); using an unregistered buffer.",
                graphOwner, static_cast<void*>(comm), size);
        }
        return NCCLWindowBuffer();
    }

    // No available buffer found, allocate a new one
    TLLM_LOG_TRACE(
        "[NCCLUtil] Allocating new NCCL window buffer for comm %p, size=%zu", static_cast<void*>(comm), size);
    int handle = static_cast<int>(commBuffers.size());
    NCCLWindowBuffer buffer = allocateAndRegisterBuffer(comm, size, handle, stream);
    // Only cache valid buffers. allocateAndRegisterBuffer returns an empty buffer when any rank
    // failed ncclMemAlloc (collective fallback to plain allreduce); caching it would leak a
    // permanently "in use" empty entry per request because releaseBuffer is a no-op for nullptr.
    if (buffer.isValid())
    {
        buffer.leaseId = mNextLeaseId++;
        commBuffers.push_back({buffer, true, getDevice(), isCapturing ? std::make_optional(graphOwner) : std::nullopt});
        addEntryUsageLocked(commBuffers.back());
    }
    else
    {
        // The host consensus inside allocateAndRegisterBuffer agreed that this request
        // cannot use symmetric memory on at least one rank. Remember the smallest failing
        // request size so repeated too-large autotuner probes do not keep stressing this path.
        recordSymmetricFailureLocked(comm, size);
    }

    return buffer;
}

void NCCLWindowAllocator::recordSymmetricFailureLocked(ncclComm_t comm, size_t size)
{
    auto failureIt = mMinSymmetricFailureSize.find(comm);
    if (failureIt == mMinSymmetricFailureSize.end())
    {
        mMinSymmetricFailureSize.emplace(comm, size);
    }
    else if (size < failureIt->second)
    {
        failureIt->second = size;
    }
}

bool NCCLWindowAllocator::clearCudaErrorIfCaptureQueryFailed(
    cudaError_t captureError, CudaGetLastErrorFunc getLastError) noexcept
{
    if (captureError == cudaSuccess)
    {
        return false;
    }
    static_cast<void>(getLastError());
    return true;
}

cudaError_t NCCLWindowAllocator::clearCudaErrorIfSymmetricAllocationFailed(
    bool localAllocOk, CudaGetLastErrorFunc getLastError) noexcept
{
    if (!localAllocOk)
    {
        return getLastError();
    }
    return cudaSuccess;
}

NCCLWindowBuffer NCCLWindowAllocator::searchBuffer(ncclComm_t comm, void* ptr) const
{
    if (!comm || !ptr)
    {
        return NCCLWindowBuffer();
    }

    std::lock_guard<std::mutex> lock(mMutex);
    return searchBufferLocked(comm, ptr);
}

void NCCLWindowAllocator::releaseBuffer(ncclComm_t comm, void* ptr)
{
    if (!comm || !ptr)
    {
        return;
    }

    std::lock_guard<std::mutex> lock(mMutex);
    auto commIt = mBufferPool.find(comm);
    if (commIt == mBufferPool.end())
    {
        return;
    }

    for (auto& entry : commIt->second)
    {
        if (entry.buffer.ptr == ptr)
        {
            if (!entry.inUse)
            {
                return;
            }
            setInUseLocked(entry, false);
            entry.reusableOnAnyStream = true;
            entry.reusableStream.reset();
            entry.releaseEpoch = 0;
            if (entry.releaseOwnerWhenUnused)
            {
                entry.graphPoolOwner.reset();
                entry.releaseOwnerWhenUnused = false;
            }
            TLLM_LOG_TRACE("[NCCLUtil] Released NCCL window buffer for comm %p: ptr=%p", static_cast<void*>(comm), ptr);
            return;
        }
    }
}

bool NCCLWindowAllocator::releaseBuffer(ncclComm_t comm, void* ptr, cudaStream_t stream)
{
    if (!comm || !ptr)
    {
        return false;
    }

    std::lock_guard<std::mutex> lock(mMutex);
    auto commIt = mBufferPool.find(comm);
    if (commIt == mBufferPool.end())
    {
        return false;
    }

    for (auto& entry : commIt->second)
    {
        if (entry.buffer.ptr != ptr || !entry.inUse)
        {
            continue;
        }
        setInUseLocked(entry, false);
        entry.reusableOnAnyStream = false;
        entry.reusableStream = stream;
        entry.releaseEpoch = mNextReleaseEpoch++;
        if (entry.releaseOwnerWhenUnused)
        {
            entry.graphPoolOwner.reset();
            entry.releaseOwnerWhenUnused = false;
        }
        TLLM_LOG_TRACE("[NCCLUtil] Explicitly released NCCL window buffer for comm %p: ptr=%p, lease=%llu",
            static_cast<void*>(comm), ptr, static_cast<unsigned long long>(entry.buffer.leaseId));
        return true;
    }
    return false;
}

uint64_t NCCLWindowAllocator::getBufferReleaseEpoch()
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mNextReleaseEpoch - 1;
}

void NCCLWindowAllocator::promoteBufferReleases(int device, uint64_t releaseEpoch)
{
    // The caller has synchronized work submitted before releaseEpoch. A later concurrent release
    // must wait for a subsequent synchronization boundary.
    std::lock_guard<std::mutex> lock(mMutex);
    for (auto& commBuffers : mBufferPool)
    {
        for (auto& entry : commBuffers.second)
        {
            if (entry.device == device && !entry.inUse && entry.reusableStream.has_value()
                && entry.releaseEpoch <= releaseEpoch)
            {
                entry.reusableOnAnyStream = true;
                entry.reusableStream.reset();
                entry.releaseEpoch = 0;
            }
        }
    }
}

void NCCLWindowAllocator::registerTensorLease(
    ncclComm_t comm, c10::StorageImpl const* storage, void* ptr, uint64_t leaseId, int device)
{
    if (!comm || !storage || !ptr || leaseId == 0)
    {
        return;
    }

    std::lock_guard<std::mutex> lock(mMutex);
    auto const stackIt = mTensorLeaseScopeStacks.find(getTensorLeaseScopeKey(device));
    TensorLeaseScope* scope = nullptr;
    if (stackIt != mTensorLeaseScopeStacks.end() && !stackIt->second.empty())
    {
        scope = &stackIt->second.back();
    }
    auto const inserted = mTensorLeases.emplace(storage, TensorLease{comm, ptr, leaseId, scope}).second;
    TLLM_CHECK_WITH_INFO(inserted, "NCCL window storage already has an active lease");
    if (scope)
    {
        scope->storages.insert(storage);
    }
}

size_t NCCLWindowAllocator::beginTensorLeaseScope(std::vector<c10::StorageImpl const*> const& inputStorages, int device)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto& scopeStack = mTensorLeaseScopeStacks[getTensorLeaseScopeKey(device)];
    auto const entryDepth = scopeStack.size();
    scopeStack.emplace_back();
    auto* scope = &scopeStack.back();

    for (auto const* storage : inputStorages)
    {
        auto leaseIt = mTensorLeases.find(storage);
        if (leaseIt == mTensorLeases.end())
        {
            continue;
        }
        if (leaseIt->second.scope)
        {
            leaseIt->second.scope->storages.erase(storage);
        }
        leaseIt->second.scope = scope;
        scope->storages.insert(storage);
    }
    return entryDepth;
}

void NCCLWindowAllocator::endTensorLeaseScope(std::vector<c10::StorageImpl const*> const& outputStorages, int device,
    cudaStream_t stream, bool failed, std::optional<size_t> entryDepth)
{
    std::unordered_set<c10::StorageImpl const*> const escapedStorages(outputStorages.begin(), outputStorages.end());

    std::lock_guard<std::mutex> lock(mMutex);
    auto stackIt = mTensorLeaseScopeStacks.find(getTensorLeaseScopeKey(device));
    TLLM_CHECK_WITH_INFO(stackIt != mTensorLeaseScopeStacks.end() && !stackIt->second.empty(),
        "NCCL window tensor lease scope stack is empty for device %d on the current thread", device);
    auto& scopeStack = stackIt->second;
    auto const targetDepth = entryDepth.value_or(scopeStack.size() - 1);
    TLLM_CHECK_WITH_INFO(targetDepth < scopeStack.size(), "Invalid NCCL window tensor scope entry depth");
    TLLM_CHECK_WITH_INFO(
        failed || scopeStack.size() == targetDepth + 1, "Unbalanced NCCL window tensor scopes on successful exit");
    auto finishLease = [&](TensorLease const& lease)
    {
        if (failed)
        {
            quarantineTensorLeaseLocked(lease);
        }
        else
        {
            releaseTensorLeaseLocked(lease, stream);
        }
    };

    while (scopeStack.size() > targetDepth)
    {
        // Carry explicitly escaped storages through interrupted child scopes to the surviving parent.
        auto& scope = scopeStack.back();
        auto* parentScope = scopeStack.size() > 1 ? &scopeStack[scopeStack.size() - 2] : nullptr;
        for (auto const* storage : scope.storages)
        {
            auto leaseIt = mTensorLeases.find(storage);
            TLLM_CHECK_WITH_INFO(
                leaseIt != mTensorLeases.end(), "NCCL window tensor scope contains an unknown storage");
            if (escapedStorages.find(storage) != escapedStorages.end())
            {
                leaseIt->second.scope = parentScope;
                if (parentScope)
                {
                    parentScope->storages.insert(storage);
                }
                continue;
            }

            auto const releasedLease = leaseIt->second;
            mTensorLeases.erase(leaseIt);
            finishLease(releasedLease);
        }

        for (auto const& detachedLease : scope.detachedLeases)
        {
            finishLease(detachedLease);
        }
        scopeStack.pop_back();
    }
    if (scopeStack.empty())
    {
        mTensorLeaseScopeStacks.erase(stackIt);
    }
}

void NCCLWindowAllocator::releaseTensorLeaseScopeLeases(
    std::vector<c10::StorageImpl const*> const& keptStorages, int device, cudaStream_t stream)
{
    std::unordered_set<c10::StorageImpl const*> const kept(keptStorages.begin(), keptStorages.end());

    std::lock_guard<std::mutex> lock(mMutex);
    auto const stackIt = mTensorLeaseScopeStacks.find(getTensorLeaseScopeKey(device));
    if (stackIt == mTensorLeaseScopeStacks.end() || stackIt->second.empty())
    {
        static std::once_flag noScopeWarning;
        std::call_once(noScopeWarning,
            []
            {
                TLLM_LOG_WARNING(
                    "[NCCLUtil] No NCCL window tensor lease scope is open on this thread, so no lease is released. "
                    "Unscoped window tensor destructors can quarantine their buffers and abort when lifecycle "
                    "assertions are enabled. Run eager models inside nccl_window_tensor_scope.");
            });
        assertLifecycleWarning();
        return;
    }
    auto& scope = stackIt->second.back();
    for (auto storageIt = scope.storages.begin(); storageIt != scope.storages.end();)
    {
        if (kept.find(*storageIt) != kept.end())
        {
            ++storageIt;
            continue;
        }
        auto const leaseIt = mTensorLeases.find(*storageIt);
        TLLM_CHECK_WITH_INFO(leaseIt != mTensorLeases.end(), "NCCL window tensor scope contains an unknown storage");
        auto const releasedLease = leaseIt->second;
        mTensorLeases.erase(leaseIt);
        storageIt = scope.storages.erase(storageIt);
        releaseTensorLeaseLocked(releasedLease, stream);
    }
    for (auto const& detachedLease : scope.detachedLeases)
    {
        releaseTensorLeaseLocked(detachedLease, stream);
    }
    scope.detachedLeases.clear();
}

bool NCCLWindowAllocator::releaseTensorBuffer(ncclComm_t comm, c10::StorageImpl const* storage, cudaStream_t stream)
{
    if (!comm || !storage)
    {
        return false;
    }

    std::lock_guard<std::mutex> lock(mMutex);
    return releaseTensorBufferLocked(storage, stream, comm);
}

bool NCCLWindowAllocator::releaseTensorBuffer(c10::StorageImpl const* storage, cudaStream_t stream)
{
    if (!storage)
    {
        return false;
    }

    std::lock_guard<std::mutex> lock(mMutex);
    return releaseTensorBufferLocked(storage, stream, nullptr);
}

bool NCCLWindowAllocator::releaseTensorBufferLocked(
    c10::StorageImpl const* storage, cudaStream_t stream, ncclComm_t expectedComm)
{
    auto const leaseIt = mTensorLeases.find(storage);
    if (leaseIt == mTensorLeases.end() || (expectedComm && leaseIt->second.comm != expectedComm))
    {
        return false;
    }

    auto const lease = leaseIt->second;
    if (lease.scope)
    {
        lease.scope->storages.erase(storage);
    }
    mTensorLeases.erase(leaseIt);
    return releaseTensorLeaseLocked(lease, stream);
}

bool NCCLWindowAllocator::releaseTensorLeaseLocked(TensorLease const& tensorLease, cudaStream_t stream)
{
    auto commIt = mBufferPool.find(tensorLease.comm);
    if (commIt == mBufferPool.end())
    {
        return false;
    }
    for (auto& entry : commIt->second)
    {
        if (entry.buffer.ptr != tensorLease.ptr || entry.buffer.leaseId != tensorLease.leaseId || !entry.inUse)
        {
            continue;
        }
        setInUseLocked(entry, false);
        entry.reusableOnAnyStream = false;
        entry.reusableStream = stream;
        entry.releaseEpoch = mNextReleaseEpoch++;
        if (entry.releaseOwnerWhenUnused)
        {
            entry.graphPoolOwner.reset();
            entry.releaseOwnerWhenUnused = false;
        }
        TLLM_LOG_TRACE("[NCCLUtil] Explicitly released NCCL window tensor for comm %p: ptr=%p, lease=%llu",
            static_cast<void*>(tensorLease.comm), tensorLease.ptr,
            static_cast<unsigned long long>(tensorLease.leaseId));
        return true;
    }
    return false;
}

void NCCLWindowAllocator::quarantineTensorLeaseLocked(TensorLease const& tensorLease)
{
    auto commIt = mBufferPool.find(tensorLease.comm);
    if (commIt == mBufferPool.end())
    {
        return;
    }
    for (auto& entry : commIt->second)
    {
        if (entry.buffer.ptr != tensorLease.ptr || entry.buffer.leaseId != tensorLease.leaseId || !entry.inUse)
        {
            continue;
        }
        setInUseLocked(entry, false);
        entry.reusableOnAnyStream = false;
        entry.reusableStream.reset();
        entry.releaseEpoch = 0;
        if (entry.releaseOwnerWhenUnused)
        {
            entry.graphPoolOwner.reset();
            entry.releaseOwnerWhenUnused = false;
        }
        TLLM_LOG_DEBUG("[NCCLUtil] Quarantining NCCL window lease %llu on comm %p after a failed tensor lease scope.",
            static_cast<unsigned long long>(tensorLease.leaseId), static_cast<void*>(tensorLease.comm));
        return;
    }
}

void NCCLWindowAllocator::releaseBufferFromDestructor(ncclComm_t comm, void* ptr, uint64_t leaseId)
{
    if (!comm || !ptr || leaseId == 0)
    {
        return;
    }

    std::lock_guard<std::mutex> lock(mMutex);
    for (auto it = mTensorLeases.begin(); it != mTensorLeases.end(); ++it)
    {
        auto const lease = it->second;
        if (lease.comm != comm || lease.ptr != ptr || lease.leaseId != leaseId)
        {
            continue;
        }

        if (lease.scope)
        {
            // Storage lifetime inside a scope is intentionally irrelevant. The scope retains the
            // lease generation and releases it at the same logical boundary on every rank.
            lease.scope->storages.erase(it->first);
            lease.scope->detachedLeases.push_back(lease);
            mTensorLeases.erase(it);
            return;
        }

        mTensorLeases.erase(it);
        break;
    }

    auto commIt = mBufferPool.find(comm);
    if (commIt == mBufferPool.end())
    {
        return;
    }

    for (auto& entry : commIt->second)
    {
        if (entry.buffer.ptr != ptr || entry.buffer.leaseId != leaseId || !entry.inUse)
        {
            continue;
        }
        setInUseLocked(entry, false);
        entry.reusableOnAnyStream = false;
        entry.reusableStream.reset();
        entry.releaseEpoch = 0;
        if (entry.releaseOwnerWhenUnused)
        {
            entry.graphPoolOwner.reset();
            entry.releaseOwnerWhenUnused = false;
        }
        if (markFallbackWarningLoggedLocked(comm, FallbackWarning::kDestructorFallback))
        {
            TLLM_LOG_WARNING(
                "[NCCLUtil] NCCL window lease %llu on comm %p was released by its tensor destructor instead of "
                "an explicit final consumer. Check for a missing enclosing NCCL window tensor lease scope or "
                "final-consumer release. Quarantining this buffer until communicator teardown; enabled lifecycle "
                "assertions can abort here.",
                static_cast<unsigned long long>(leaseId), static_cast<void*>(comm));
            assertLifecycleWarning();
        }
        else
        {
            TLLM_LOG_DEBUG(
                "[NCCLUtil] Another NCCL window lease was released by its tensor destructor on comm %p; "
                "quarantining the buffer.",
                static_cast<void*>(comm));
        }
        return;
    }
}

void NCCLWindowAllocator::assertLifecycleWarning() const noexcept
{
#if TLLM_NCCL_WINDOW_LIFECYCLE_ASSERT
    if (!mSuppressLifecycleWarningAssertionsForTest.load(std::memory_order_relaxed))
    {
        std::abort();
    }
#endif
}

ncclWindow_t NCCLWindowAllocator::getWindow(ncclComm_t comm, void* ptr) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    NCCLWindowBuffer buffer = searchBufferLocked(comm, ptr);
    return buffer.isValid() ? buffer.window : nullptr;
}

size_t NCCLWindowAllocator::getSize(ncclComm_t comm, void* ptr) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    NCCLWindowBuffer buffer = searchBufferLocked(comm, ptr);
    return buffer.isValid() ? buffer.size : 0;
}

NCCLWindowBuffer NCCLWindowAllocator::getBufferInfo(ncclComm_t comm, void* ptr) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    return searchBufferLocked(comm, ptr);
}

size_t NCCLWindowAllocator::getBufferCount(ncclComm_t comm) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto commIt = mBufferPool.find(comm);
    return commIt != mBufferPool.end() ? commIt->second.size() : 0;
}

bool NCCLWindowAllocator::hasRequestedBuffers() const noexcept
{
    return mBufferRequested.load(std::memory_order_relaxed);
}

size_t NCCLWindowAllocator::getBufferInUseCount(ncclComm_t comm) const
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto commIt = mBufferPool.find(comm);
    if (commIt == mBufferPool.end())
    {
        return 0;
    }

    size_t count = 0;
    for (auto const& entry : commIt->second)
    {
        if (entry.inUse)
        {
            ++count;
        }
    }
    return count;
}

NCCLWindowAllocator::DeviceUsage NCCLWindowAllocator::getDeviceUsage(int device) const
{
    std::lock_guard<std::mutex> lock(mUsageMutex);
    auto const it = mDeviceUsage.find(device);
    return it != mDeviceUsage.end() ? it->second : DeviceUsage{};
}

void NCCLWindowAllocator::addEntryUsageLocked(BufferEntry const& entry)
{
    std::lock_guard<std::mutex> lock(mUsageMutex);
    auto& usage = mDeviceUsage[entry.device];
    ++usage.bufferCount;
    usage.totalBytes += entry.buffer.size;
    if (entry.inUse)
    {
        usage.inUseBytes += entry.buffer.size;
    }
}

void NCCLWindowAllocator::removeEntryUsageLocked(BufferEntry const& entry)
{
    std::lock_guard<std::mutex> lock(mUsageMutex);
    auto& usage = mDeviceUsage[entry.device];
    --usage.bufferCount;
    usage.totalBytes -= entry.buffer.size;
    if (entry.inUse)
    {
        usage.inUseBytes -= entry.buffer.size;
    }
}

void NCCLWindowAllocator::setInUseLocked(BufferEntry& entry, bool inUse)
{
    if (entry.inUse == inUse)
    {
        return;
    }
    entry.inUse = inUse;
    std::lock_guard<std::mutex> lock(mUsageMutex);
    auto& usage = mDeviceUsage[entry.device];
    if (inUse)
    {
        usage.inUseBytes += entry.buffer.size;
    }
    else
    {
        usage.inUseBytes -= entry.buffer.size;
    }
}

bool NCCLWindowAllocator::isCommValid(ncclComm_t comm) const noexcept
{
    // Simply check for null - all non-null comms are valid
    // We don't track cleaned-up comms because NCCL can reuse memory addresses,
    // making pointer-based tracking unreliable. New comms will be registered when used.
    return comm != nullptr;
}

namespace
{

bool queryNvmlPeerAccessWithWrapper(
    NVMLWrapper const& nvml, char const* localPciBusId, char const* peerPciBusId) noexcept
{
    if (localPciBusId[0] == '\0' || peerPciBusId[0] == '\0')
    {
        return false;
    }
    try
    {
        nvmlDevice_t localDev{};
        nvmlDevice_t peerDev{};
        auto const localErr = nvml.nvmlDeviceGetHandleByPciBusId(localPciBusId, &localDev);
        if (localErr != NVML_SUCCESS)
        {
            TLLM_LOG_DEBUG("[NCCLUtil] NVML local handle lookup failed for %s (err=%d).", localPciBusId,
                static_cast<int>(localErr));
            return false;
        }
        auto const peerErr = nvml.nvmlDeviceGetHandleByPciBusId(peerPciBusId, &peerDev);
        if (peerErr != NVML_SUCCESS)
        {
            TLLM_LOG_DEBUG(
                "[NCCLUtil] NVML peer handle lookup failed for %s (err=%d).", peerPciBusId, static_cast<int>(peerErr));
            return false;
        }
        nvmlGpuP2PStatus_t readStatus = NVML_P2P_STATUS_UNKNOWN;
        auto const readErr = nvml.nvmlDeviceGetP2PStatus(localDev, peerDev, NVML_P2P_CAPS_INDEX_READ, &readStatus);
        if (readErr != NVML_SUCCESS)
        {
            TLLM_LOG_DEBUG("[NCCLUtil] NVML P2P read status query failed for %s -> %s (err=%d).", localPciBusId,
                peerPciBusId, static_cast<int>(readErr));
            return false;
        }
        nvmlGpuP2PStatus_t writeStatus = NVML_P2P_STATUS_UNKNOWN;
        auto const writeErr = nvml.nvmlDeviceGetP2PStatus(localDev, peerDev, NVML_P2P_CAPS_INDEX_WRITE, &writeStatus);
        if (writeErr != NVML_SUCCESS)
        {
            TLLM_LOG_DEBUG("[NCCLUtil] NVML P2P write status query failed for %s -> %s (err=%d).", localPciBusId,
                peerPciBusId, static_cast<int>(writeErr));
            return false;
        }
        return readStatus == NVML_P2P_STATUS_OK && writeStatus == NVML_P2P_STATUS_OK;
    }
    catch (std::exception const& err)
    {
        TLLM_LOG_DEBUG("[NCCLUtil] NVML P2P query threw for %s -> %s: %s", localPciBusId, peerPciBusId, err.what());
        return false;
    }
    catch (...)
    {
        TLLM_LOG_DEBUG(
            "[NCCLUtil] NVML P2P query threw an unknown exception for %s -> %s.", localPciBusId, peerPciBusId);
        return false;
    }
}

} // namespace

NCCLWindowAllocator::PeerDeviceInfo NCCLWindowAllocator::queryLocalDeviceInfo(
    ncclComm_t comm, int commDevice) const noexcept
{
    PeerDeviceInfo info{};
    CudaDeviceGetPciBusIdFunc pciBusIdFunc = nullptr;
    {
        std::lock_guard<std::mutex> lock(mCapabilityHooksMutex);
        pciBusIdFunc = mDevicePciBusIdFunc;
    }
    cudaError_t const busErr = pciBusIdFunc(info.pciBusId, static_cast<int>(sizeof(info.pciBusId)), commDevice);
    if (busErr != cudaSuccess || info.pciBusId[0] == '\0')
    {
        static_cast<void>(cudaGetLastError());
        TLLM_LOG_WARNING(
            "[NCCLUtil] Failed to query PCI bus ID for device %d (%s); disabling NCCL symmetric window registration "
            "for comm %p.",
            commDevice, cudaGetErrorString(busErr), static_cast<void*>(comm));
        return info;
    }
    info.pciBusId[sizeof(info.pciBusId) - 1] = '\0';
    info.valid = 1;
    return info;
}

bool NCCLWindowAllocator::checkLocalPeersP2p(ncclComm_t comm, int myDevice, PeerDeviceInfo const& myInfo,
    std::vector<PeerDeviceInfo> const& localPeers) const noexcept
{
    if (myInfo.valid == 0)
    {
        return false;
    }
    CudaDeviceGetByPciBusIdFunc byBusIdFunc = nullptr;
    CudaDeviceCanAccessPeerFunc canAccessFunc = nullptr;
    NvmlPeerAccessFunc nvmlFunc = nullptr;
    {
        std::lock_guard<std::mutex> lock(mCapabilityHooksMutex);
        byBusIdFunc = mDeviceByPciBusIdFunc;
        canAccessFunc = mCanAccessPeerFunc;
        nvmlFunc = mNvmlPeerAccessFunc;
    }
    std::optional<NvmlManager> nvmlManager;
    for (auto const& peer : localPeers)
    {
        if (peer.valid == 0)
        {
            return false;
        }
        if (std::strncmp(peer.pciBusId, myInfo.pciBusId, sizeof(myInfo.pciBusId)) == 0)
        {
            continue;
        }
        int peerDevice = -1;
        cudaError_t const byBusErr = byBusIdFunc(&peerDevice, peer.pciBusId);
        if (byBusErr == cudaSuccess && peerDevice >= 0)
        {
            int canAccessPeer = 0;
            cudaError_t const p2pErr = canAccessFunc(&canAccessPeer, myDevice, peerDevice);
            if (p2pErr != cudaSuccess)
            {
                static_cast<void>(cudaGetLastError());
                TLLM_LOG_WARNING(
                    "[NCCLUtil] Peer access query (%d -> %d) failed (%s); disabling NCCL symmetric window "
                    "registration for comm %p.",
                    myDevice, peerDevice, cudaGetErrorString(p2pErr), static_cast<void*>(comm));
                return false;
            }
            if (canAccessPeer == 0)
            {
                TLLM_LOG_WARNING(
                    "[NCCLUtil] CUDA P2P is not supported between local devices %d and %d; disabling NCCL symmetric "
                    "window registration for comm %p.",
                    myDevice, peerDevice, static_cast<void*>(comm));
                return false;
            }
        }
        else if (byBusErr == cudaErrorInvalidDevice)
        {
            static_cast<void>(cudaGetLastError());
            bool peerOk = false;
            if (nvmlFunc != nullptr)
            {
                peerOk = nvmlFunc(myInfo.pciBusId, peer.pciBusId);
            }
            else
            {
                try
                {
                    if (!nvmlManager.has_value())
                    {
                        nvmlManager.emplace();
                    }
                    peerOk = queryNvmlPeerAccessWithWrapper(nvmlManager->wrapper(), myInfo.pciBusId, peer.pciBusId);
                }
                catch (std::exception const& err)
                {
                    TLLM_LOG_DEBUG("[NCCLUtil] NvmlManager initialization failed for %s -> %s: %s", myInfo.pciBusId,
                        peer.pciBusId, err.what());
                    peerOk = false;
                }
                catch (...)
                {
                    TLLM_LOG_DEBUG(
                        "[NCCLUtil] NvmlManager initialization failed with an unknown exception for %s -> %s.",
                        myInfo.pciBusId, peer.pciBusId);
                    peerOk = false;
                }
            }
            if (!peerOk)
            {
                TLLM_LOG_WARNING(
                    "[NCCLUtil] Could not confirm P2P access to same-host masked peer GPU %s from %s (missing P2P or "
                    "NVML query failed); disabling NCCL symmetric window registration for comm %p.",
                    peer.pciBusId, myInfo.pciBusId, static_cast<void*>(comm));
                return false;
            }
        }
        else
        {
            static_cast<void>(cudaGetLastError());
            TLLM_LOG_WARNING(
                "[NCCLUtil] Failed to resolve same-host peer GPU %s (%s); disabling NCCL symmetric window "
                "registration for comm %p.",
                peer.pciBusId, cudaGetErrorString(byBusErr), static_cast<void*>(comm));
            return false;
        }
    }
    return true;
}

NCCLWindowBuffer NCCLWindowAllocator::allocateAndRegisterBuffer(
    ncclComm_t comm, size_t size, int handle, cudaStream_t /*stream*/)
{
    // Allocation may fail on only some ranks and leave a sticky CUDA error. Clear it so every
    // rank can reach the host vote, including ranks whose symmetric allocation failed.
    void* ncclPtr = nullptr;
    auto const allocResult = ncclMemAlloc(&ncclPtr, size);
    TLLM_NCCL_CHECK_WARN(allocResult);
    bool const localAllocOk = allocResult == ncclSuccess && ncclPtr != nullptr;
    NcclMemGuard ncclGuard{ncclPtr};
    clearCudaErrorIfSymmetricAllocationFailed(localAllocOk);

    // Window registration is collective: all ranks must agree before entering it. This vote
    // uses host memory and completes immediately, even while a CUDA stream is being captured.
    bool const allAllocOk = hostAllTrue(comm, localAllocOk);

    if (!allAllocOk)
    {
        if (localAllocOk)
        {
            TLLM_LOG_WARNING(
                "[NCCLUtil] ncclMemAlloc failed on at least one other rank; "
                "freeing local allocation (size=%zu) and aborting window registration on all ranks.",
                size);
        }
        return NCCLWindowBuffer{}; // ncclGuard frees ncclPtr
    }

    // Register with NCCL as a window. This is collective, so all ranks must reach it.
    // Failure here is non-fatal: warn and fall back to regular allreduce.
    // ncclGuard frees ncclPtr on return.
    ncclWindow_t window = nullptr;
    ncclResult_t const regResult = mWindowRegisterFunc(comm, ncclPtr, size, &window, NCCL_WIN_COLL_SYMMETRIC);
    TLLM_NCCL_CHECK_WARN(regResult);
    if (regResult != ncclSuccess)
    {
        return NCCLWindowBuffer{};
    }

    // Success. Transfer ownership to the returned buffer.
    ncclGuard.release();
    NCCLWindowBuffer buffer{ncclPtr, handle, size, window};
    TLLM_LOG_TRACE("[NCCLUtil] Allocated and registered NCCL window buffer: handle=%d, ptr=%p, size=%zu, window=%p",
        handle, buffer.ptr, buffer.size, static_cast<void*>(buffer.window));
    return buffer;
}

NCCLWindowBuffer NCCLWindowAllocator::searchBufferLocked(ncclComm_t comm, void* ptr) const
{
    auto commIt = mBufferPool.find(comm);
    if (commIt == mBufferPool.end())
    {
        return NCCLWindowBuffer();
    }

    for (auto const& entry : commIt->second)
    {
        if (entry.buffer.ptr == ptr)
        {
            return entry.buffer;
        }
    }

    return NCCLWindowBuffer();
}

void NCCLWindowAllocator::registerBufferCleanup(ncclComm_t comm)
{
    // Don't register if already registered
    if (mRegisteredComms.find(comm) != mRegisteredComms.end())
    {
        return;
    }

    mRegisteredComms.insert(comm);

    // Register cleanup with the resource manager
    NcclCommResourceManager::getInstance().registerResource(
        comm, [this, comm]() { this->cleanupBuffersForComm(comm); }, "NCCLWindowAllocator");
}

void NCCLWindowAllocator::cleanupBuffersForComm(ncclComm_t comm) noexcept
{
    if (!comm)
    {
        return;
    }

    // Synchronize CUDA to ensure all operations using these buffers are complete
    // before we deregister windows and free memory
    cudaError_t cudaErr = cudaDeviceSynchronize();
    if (cudaErr != cudaSuccess)
    {
        TLLM_LOG_WARNING("[NCCLUtil] cudaDeviceSynchronize failed with error: %d before cleanup for comm %p", cudaErr,
            static_cast<void*>(comm));
        // Continue anyway - the sync failure might be from a previous error
    }

    std::lock_guard<std::mutex> lock(mMutex);

    for (auto it = mTensorLeases.begin(); it != mTensorLeases.end();)
    {
        if (it->second.comm != comm)
        {
            ++it;
            continue;
        }
        if (it->second.scope)
        {
            it->second.scope->storages.erase(it->first);
        }
        it = mTensorLeases.erase(it);
    }

    for (auto& stackEntry : mTensorLeaseScopeStacks)
    {
        for (auto& scope : stackEntry.second)
        {
            auto& detachedLeases = scope.detachedLeases;
            detachedLeases.erase(std::remove_if(detachedLeases.begin(), detachedLeases.end(),
                                     [comm](TensorLease const& lease) { return lease.comm == comm; }),
                detachedLeases.end());
        }
    }

    // Check if we've already cleaned up this communicator
    if (mRegisteredComms.find(comm) == mRegisteredComms.end())
    {
        // Already cleaned up or never registered
        return;
    }

    auto commIt = mBufferPool.find(comm);
    if (commIt == mBufferPool.end())
    {
        // No buffers to clean up, but mark as cleaned
        mRegisteredComms.erase(comm);
        mMinSymmetricFailureSize.erase(comm);
        mLoggedFallbackWarnings.erase(comm);
        return;
    }

    TLLM_LOG_TRACE(
        "[NCCLUtil] Cleaning up %zu NCCL window buffers for comm %p", commIt->second.size(), static_cast<void*>(comm));

    // Check for buffers still in use - this shouldn't happen if cleanup is called properly,
    // but we log a warning if it does
    size_t inUseCount = 0;
    size_t totalBytes = 0;
    for (auto const& entry : commIt->second)
    {
        totalBytes += entry.buffer.size;
        if (entry.inUse)
        {
            ++inUseCount;
        }
    }
    if (inUseCount > 0)
    {
        TLLM_LOG_WARNING(
            "[NCCLUtil] Cleaning up %zu buffers still marked as in-use for comm %p. "
            "This may indicate buffers weren't properly released before cleanup.",
            inUseCount, static_cast<void*>(comm));
    }
    TLLM_LOG_DEBUG("[NCCLUtil] NCCL window allocator teardown for comm %p: %zu buffers, %zu bytes total",
        static_cast<void*>(comm), commIt->second.size(), totalBytes);

    for (auto& entry : commIt->second)
    {
        if (entry.buffer.isValid())
        {
            // Deregister the window - the communicator is still valid at this point
            // (cleanup happens before ncclCommDestroy), but we need to be careful
            // if buffers are still in use by active operations
            if (entry.buffer.window && comm)
            {
                // Note: Even if buffer is marked inUse, we must deregister since
                // the communicator is being destroyed. The communicator is valid,
                // but we should handle potential errors gracefully.
                ncclResult_t result = ncclCommWindowDeregister(comm, entry.buffer.window);
                if (result != ncclSuccess)
                {
                    TLLM_LOG_WARNING(
                        "[NCCLUtil] ncclCommWindowDeregister failed with error: %d for comm %p, "
                        "window %p (buffer inUse: %d)",
                        result, static_cast<void*>(comm), static_cast<void*>(entry.buffer.window), entry.inUse);
                }
            }

            // Free device memory using ncclMemFree
            // This should be safe even if deregister failed
            if (entry.buffer.ptr)
            {
                try
                {
                    ncclResult_t ncclResult = ncclMemFree(entry.buffer.ptr);
                    if (ncclResult != ncclSuccess)
                    {
                        TLLM_LOG_WARNING("[NCCLUtil] ncclMemFree failed with error: %d", ncclResult);
                    }
                }
                catch (...)
                {
                    TLLM_LOG_ERROR("[NCCLUtil] Exception during ncclMemFree for ptr %p", entry.buffer.ptr);
                }
            }

            TLLM_LOG_TRACE(
                "[NCCLUtil] Freed NCCL window buffer: ptr=%p, size=%zu", entry.buffer.ptr, entry.buffer.size);
        }
    }

    for (auto const& entry : commIt->second)
    {
        removeEntryUsageLocked(entry);
    }
    mBufferPool.erase(commIt);
    mRegisteredComms.erase(comm);
    mMinSymmetricFailureSize.erase(comm);
    mLoggedFallbackWarnings.erase(comm);
}

#endif // NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)

} // namespace common::nccl_util

TRTLLM_NAMESPACE_END

#endif // ENABLE_MULTI_DEVICE
