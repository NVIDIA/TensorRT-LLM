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

#pragma once

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/logger.h"
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace tensorrt_llm::executor::kv_cache
{

enum class MemoryType : uint8_t
{
    kDRAM,
    kVRAM,
    kBLK,
    kOBJ,
    kFILE
};

// `MemoryDesc` is used to describe a memory region, which can then be designated
// as the source or destination of read/write operations.
class MemoryDesc
{
public:
    MemoryDesc(std::vector<char> const& vec, uint32_t deviceId = 0)
        : mAddr{reinterpret_cast<uintptr_t>(vec.data())}
        , mLen{vec.size()}
        , mDeviceId{deviceId}
    {
    }

    MemoryDesc(void* addr, size_t len, uint32_t deviceId)
        : mAddr{reinterpret_cast<uintptr_t>(addr)}
        , mLen{len}
        , mDeviceId{deviceId}
    {
    }

    MemoryDesc(uintptr_t addr, size_t len, uint32_t deviceId)
        : mAddr{addr}
        , mLen{len}
        , mDeviceId{deviceId}
    {
    }

    [[nodiscard]] uintptr_t getAddr() const noexcept
    {
        return mAddr;
    }

    [[nodiscard]] size_t getLen() const noexcept
    {
        return mLen;
    }

    [[nodiscard]] uint32_t getDeviceId() const noexcept
    {
        return mDeviceId;
    }

    static void serialize(MemoryDesc const& memoryDesc, std::ostream& os);
    [[nodiscard]] static MemoryDesc deserialize(std::istream& is);
    [[nodiscard]] static size_t serializedSize(MemoryDesc const& memoryDesc);

private:
    uintptr_t mAddr;
    size_t mLen;
    uint32_t mDeviceId;
};

class MemoryDescs
{
public:
    MemoryDescs(MemoryType type, std::vector<MemoryDesc> descs)
        : mType{type}
        , mDescs{std::move(descs)}
    {
    }

    [[nodiscard]] MemoryType getType() const noexcept
    {
        return mType;
    }

    [[nodiscard]] std::vector<MemoryDesc> const& getDescs() const noexcept
    {
        return mDescs;
    }

private:
    MemoryType mType;
    std::vector<MemoryDesc> mDescs;
};

class FileDesc
{
public:
    FileDesc(std::string const& filename, int flags, mode_t mode, size_t len)
        : mLen{len}
    {
        int fd = ::open(filename.c_str(), flags, mode);
        TLLM_CHECK_WITH_INFO(fd >= 0, "Failed to open '%s' (GDS)", filename.c_str());
        this->fd = fd;
    }

    FileDesc(FileDesc&& other) noexcept
        : fd(other.fd)
        , mLen(other.mLen)
    {
        other.fd = -1;
        other.mLen = 0;
    }

    FileDesc& operator=(FileDesc&& other) noexcept
    {
        if (this != &other)
        {
            if (fd != -1)
                ::close(fd);
            fd = other.fd;
            mLen = other.mLen;
            other.fd = -1;
            other.mLen = 0;
        }
        return *this;
    }

    ~FileDesc()
    {
        if (fd != -1)
            ::close(fd);
    }

    [[nodiscard]] uint64_t getFd() const noexcept
    {
        return fd;
    }

    [[nodiscard]] size_t getLen() const noexcept
    {
        return mLen;
    }

    FileDesc(FileDesc const&) = delete;
    FileDesc& operator=(FileDesc const&) = delete;

private:
    int fd;
    size_t mLen;
};

class FileDescs
{
public:
    FileDescs(std::vector<FileDesc>&& descs)
        : mDescs(std::move(descs))
    {
    }

    [[nodiscard]] std::vector<FileDesc> const& getDescs() const noexcept
    {
        return mDescs;
    }

private:
    std::vector<FileDesc> mDescs;
};

using TransferDescs = MemoryDescs;
using RegisterDescs = MemoryDescs;
using SyncMessage = std::string;
using ConnectionInfoType = std::string;

/// Per-region VMM chunk info used for splitting descriptors at chunk boundaries.
struct VramRegionInfo
{
    size_t totalLen;
    size_t chunkSize; ///< 0 = cudaMalloc (no split), >0 = VMM chunk size
};

/// Region map: virtual base address → region info.
using VramRegionMap = std::map<uintptr_t, VramRegionInfo>;

/// Backend-agnostic VMM descriptor split utilities (no NIXL dependency).
struct VmmDescSplitter
{
    /// @brief Look up VMM chunk info for an address from a region map.
    /// @return {chunkSize, regionBase}. Returns {0, 0} if address is not in any region.
    [[nodiscard]] static std::pair<size_t, uintptr_t> lookupChunkInfo(uintptr_t addr, VramRegionMap const& regionMap);

    /// @brief Split VRAM descs at chunk boundaries using a pre-built region map.
    /// For non-VRAM or addresses not in the map, descs pass through unchanged.
    [[nodiscard]] static MemoryDescs splitDescsWithRegionMap(MemoryDescs const& descs, VramRegionMap const& regionMap);

    /// @brief Split paired src/dst descs at chunk boundaries, then coalesce contiguous pieces.
    /// src is split by localRegionMap, dst is split by remoteRegionMap; each piece size is
    /// min(srcPiece, dstPiece, remaining). Pairs are sorted by src address, and adjacent pieces
    /// whose src AND dst are both contiguous (same deviceId) are merged — but a merged desc never
    /// crosses a chunk boundary on either side, and never spans two distinct regions, so every
    /// output desc stays within a single registered memory region. Merging requires region
    /// metadata: a piece whose address misses the region map on either side is never merged,
    /// because two unknown regions are indistinguishable and a merge could cross a chunk or
    /// registration boundary. With no region metadata the result is split-only. For kDRAM pairs,
    /// coalescing engages when enableCoalesce is true and both region maps are non-empty; other
    /// non-kVRAM descs (or kDRAM without region metadata) pass through unchanged.
    /// @param enableCoalesce When false, only split at chunk boundaries without merging pieces.
    [[nodiscard]] static std::pair<MemoryDescs, MemoryDescs> splitAndCoalesceTransferDescs(MemoryDescs const& srcDescs,
        MemoryDescs const& dstDescs, VramRegionMap const& localRegionMap, VramRegionMap const& remoteRegionMap,
        bool enableCoalesce = true);

    /// @brief Split VRAM descs at VMM chunk boundaries detected via cuMemGetAddressRange.
    /// For cudaMalloc memory (single allocation), descs pass through unchanged.
    /// @param[out] detectedChunkSize Set to the VMM chunk size if detected, 0 otherwise.
    [[nodiscard]] static MemoryDescs splitVmmDescs(MemoryDescs const& descs, size_t& detectedChunkSize);

    /// @brief Build a VramRegionMap by probing each VRAM descriptor with cuMemGetAddressRange.
    /// For each descriptor, detects whether it spans multiple VMM chunks and records {totalLen, chunkSize}.
    /// @param descs VRAM memory descriptors to probe.
    /// @return Region map with per-descriptor VMM info (chunkSize=0 for cudaMalloc memory).
    [[nodiscard]] static VramRegionMap detectVramRegionMap(MemoryDescs const& descs);
};

/// VMM region metadata exchanged between agents for chunk boundary calculations.
struct VramRegionMeta
{
    uintptr_t baseAddr;
    size_t totalLen;
    size_t chunkSize; ///< 0 = cudaMalloc (no split), >0 = VMM chunk size
};

// `AgentDesc` carries the backend metadata needed to connect to an agent, plus optional
// backend-independent metadata used by higher-level transfer paths.
class AgentDesc final
{
public:
    AgentDesc(std::string backendAgentDesc)
        : mBackendAgentDesc{std::move(backendAgentDesc)}
    {
    }

    AgentDesc(std::string backendAgentDesc, std::vector<VramRegionMeta> vramRegions, std::string bounceHandshake = {},
        std::vector<VramRegionMeta> dramRegions = {}, std::string directPeerCopyExport = {})
        : mBackendAgentDesc{std::move(backendAgentDesc)}
        , mVramRegions{std::move(vramRegions)}
        , mBounceHandshake{std::move(bounceHandshake)}
        , mDramRegions{std::move(dramRegions)}
        , mDirectPeerCopyExport{std::move(directPeerCopyExport)}
    {
    }

    [[nodiscard]] std::string const& getBackendAgentDesc() const noexcept
    {
        return mBackendAgentDesc;
    }

    [[nodiscard]] std::vector<VramRegionMeta> const& getVramRegions() const noexcept
    {
        return mVramRegions;
    }

    /// Optional registered DRAM regions advertised by this agent for safe contiguous DRAM coalescing.
    /// This table is a point-in-time snapshot captured at getLocalAgentDesc(): registered host DRAM
    /// layouts must remain stable for the lifetime of an exchanged AgentDesc. If host memory is
    /// re-registered (especially at the same address/length with a new registration key, where NIXL
    /// rejects an in-place loadRemoteMD() with NIXL_ERR_NOT_ALLOWED), callers must drain in-flight
    /// transfers to that peer, call invalidateRemoteAgent(), and then call loadRemoteAgent() with
    /// the freshly exchanged AgentDesc.
    [[nodiscard]] std::vector<VramRegionMeta> const& getDramRegions() const noexcept
    {
        return mDramRegions;
    }

    /// Optional NIXL-bounce capability handshake advertised by this agent.
    /// An opaque blob encoded/decoded by bounce::encodeHandshake/decodeHandshake: wire version,
    /// control-channel kind, endpoint and receive token, and effective region-size limits. Every
    /// bounce message that asks this agent to receive data must carry the receive token, so, like the
    /// NIXL metadata, the blob lets its holder write this agent's registered memory. It is empty when
    /// bounce is disabled. A caller must exchange the complete serialized AgentDesc, rather than only
    /// getBackendAgentDesc(), for the peer to receive this handshake.
    [[nodiscard]] std::string const& getBounceHandshake() const noexcept
    {
        return mBounceHandshake;
    }

    /// Opaque export of this agent's registered VRAM for direct peer copy (shareable handles or the
    /// means to fetch them, per region, with a registration epoch). Like the NIXL metadata it lets
    /// its holder write this agent's registered memory. Empty when direct peer copy is off or
    /// nothing is exportable; an empty export keeps the serialized bytes identical to an agent
    /// without direct peer copy.
    [[nodiscard]] std::string const& getDirectPeerCopyExport() const noexcept
    {
        return mDirectPeerCopyExport;
    }

    /// Serialize the entire AgentDesc (backend blob + VMM regions + bounce handshake + optional DRAM regions
    /// + optional direct peer copy export) into an opaque string.
    [[nodiscard]] std::string serialize() const;

    /// Deserialize an opaque string back into an AgentDesc.
    [[nodiscard]] static AgentDesc deserialize(std::string const& data);

private:
    std::string mBackendAgentDesc;
    std::vector<VramRegionMeta> mVramRegions;
    std::string mBounceHandshake;
    std::vector<VramRegionMeta> mDramRegions;
    std::string mDirectPeerCopyExport;
};

// `TransferOp` is an enumeration that represents the types of transfer operations.
// Currently, it supports two operations: `read` and `write`.
enum class TransferOp : uint8_t
{
    kREAD,
    kWRITE,
};

// `TransferRequest` is used to represent the transfer requests supported by the underlying agent.
class TransferRequest
{
public:
    /// @brief The constructor of `TransferRequest`.
    /// @param op Source data arrangement.
    /// @param srcDescs Description of the source memory region.
    /// @param dstDescs Description of the destination memory region.
    /// @param remoteName Name of the remote counterpart.
    /// @param syncMessage Synchronization information for the end of the transfer.
    TransferRequest(TransferOp op, TransferDescs srcDescs, TransferDescs dstDescs, std::string const& remoteName,
        std::optional<SyncMessage> syncMessage = std::nullopt)
        : mOp{op}
        , mSrcDescs{std::move(srcDescs)}
        , mDstDescs{std::move(dstDescs)}
        , mRemoteName{remoteName}
        , mSyncMessage{std::move(syncMessage)}
    {
    }

    [[nodiscard]] TransferOp getOp() const noexcept
    {
        return mOp;
    }

    [[nodiscard]] TransferDescs const& getSrcDescs() const noexcept
    {
        return mSrcDescs;
    }

    [[nodiscard]] TransferDescs const& getDstDescs() const noexcept
    {
        return mDstDescs;
    }

    [[nodiscard]] std::string const& getRemoteName() const noexcept
    {
        return mRemoteName;
    }

    [[nodiscard]] std::optional<SyncMessage> getSyncMessage() const noexcept
    {
        return mSyncMessage;
    }

private:
    TransferOp mOp;
    TransferDescs mSrcDescs;
    TransferDescs mDstDescs;
    std::string mRemoteName;
    std::optional<SyncMessage> mSyncMessage;
};

enum class TransferState : uint8_t
{
    kIN_PROGRESS,
    kSUCCESS,
    kFAILURE,
};

// Data structure for checking the status of active transfer operations.
class TransferStatus
{
public:
    virtual ~TransferStatus() = default;
    /// NIXL and bounce statuses return true only on success; backends that cannot distinguish
    /// failure from completion (mooncake) return true on any terminal state — use
    /// wait()/getLastStatus for the outcome.
    [[nodiscard]] virtual bool isCompleted() const = 0;
    virtual TransferState wait(int64_t timeout_ms = -1) const = 0;

    /// Release the backend transfer request handle. A true return means the backend accepted the handle release; it
    /// does not prove remote memory quiescence.
    [[nodiscard]] virtual bool release()
    {
        return false;
    }

    /// True when the transfer is in a terminal state but nothing proves that it stopped reading the local source and
    /// writing the destination. Then the caller must keep both the local source memory and the destination memory: it
    /// must not reuse or free them. NIXL and bounce statuses always return false.
    [[nodiscard]] virtual bool isUnquiesced() const
    {
        return false;
    }

    /// Human-readable detail for the most recent terminal state (empty when unavailable). Backends
    /// override this so a kFAILURE from wait() can carry its cause to the caller.
    [[nodiscard]] virtual std::string getLastStatusStr() const
    {
        return {};
    }

    /// Confirm that a terminal write has no outstanding bounce scatter into the destination.
    [[nodiscard]] virtual bool waitForBounceScatterDrain(int64_t /*timeoutMs*/) const
    {
        return true;
    }
};

/// How direct peer copy moves bytes. kAUTO picks per request by average descriptor size.
enum class DirectPeerCopyMethod : uint8_t
{
    kAUTO,
    kCOPY_ENGINE,
    kSM_KERNEL,
};

/// Direct peer copy: the copying agent maps a peer's exported KV memory (CUDA FABRIC or POSIX
/// file-descriptor shareable handles) into its own address space and issues the copies itself
/// (SM kernel or copy engine) instead of one NIXL operation per descriptor. Peers it cannot map
/// and requests that do not qualify keep the bounce / NIXL paths.
struct DirectPeerCopyConfig
{
    /// Off by default. When true, this agent exports its registered VRAM and maps peers it copies to.
    bool enable{false};
    DirectPeerCopyMethod copyMethod{DirectPeerCopyMethod::kAUTO};
    /// kAUTO only: a request whose average descriptor size after coalescing is at least this many
    /// bytes uses the copy engine; smaller ones use the SM kernel. The default is the measured
    /// crossover while the GPU also computes.
    uint64_t copyEngineMinBytes{128ULL << 10};
    /// Upper bound on the CTAs that the SM kernel may use. At most two CTAs share an SM. The default
    /// is the measured choice while the GPU also computes. It bounds the whole agent: every SM kernel
    /// copy runs on one stream, so their CTAs never add up.
    uint32_t smKernelMaxCtas{8};
    /// Unmap a peer's mapping that no copy used for this many seconds (a crashed peer then stops
    /// holding its memory here); the next copy re-imports it. 0 disables the idle unmap.
    double idleUnmapTimeoutS{300.0};
};

struct BaseAgentConfig
{
    std::string mName;
    bool useProgThread;
    bool multiThread;
    bool useListenThread;
    bool enableTelemetry;
    std::unordered_map<std::string, std::string> backendParams;
    std::optional<int> rank;
    std::optional<int> worldSize;
    /// Size in MiB of the agent's staging (bounce) buffer, currently implemented by the
    /// NIXL agent. 0 (default) disables the fast path; >0 enables it at that capacity.
    /// Ignored by agents without bounce support (e.g. mooncake). Routing is decided per request
    /// by the agent from descriptor shape and peer capability; callers cannot request the bounce
    /// path per transfer.
    size_t agentBufferSizeMb{0};
    /// Expert tuning knobs for the bounce pipeline, keyed by the TRTLLM_NIXL_BOUNCE_*
    /// environment-variable names without the prefix and the trailing _BYTES, lowercased (e.g.
    /// TRTLLM_NIXL_BOUNCE_MAX_CHUNK_SIZE_BYTES -> "max_chunk_size").
    /// Kept SEPARATE from backendParams on purpose: backendParams is forwarded verbatim to the
    /// backend plugin (e.g. NIXL createBackend), so bounce keys must not leak into it.
    /// Precedence: this map > environment variable > built-in default. Ignored when
    /// agentBufferSizeMb == 0.
    std::unordered_map<std::string, std::string> bounceParams;
    /// Progress thread event-wait timeout in microseconds (NIXL nixlAgentConfig::pthrDelay).
    /// 0 (default) keeps NIXL's zero-timeout polling (e.g. latency-sensitive remote-KV cache);
    /// a positive value lets the UCX progress thread wait in poll() for ceil(delay_us / 1000) ms
    /// on armed worker event fds (note: LIBFABRIC sleeps for this duration after each idle pass).
    /// Must be <= INT_MAX because NIXL's UCX progress thread casts it to int before poll().
    uint64_t progressThreadDelayUs{0};
    /// Total number of UCX workers passed to the UCX plugin's init1["num_workers"] parameter
    /// (NIXL's nixlAgentConfig ignores its num_workers field). 0 (default) defers to
    /// backendParams["num_workers"] if set, otherwise leaves the backend default unchanged.
    /// Ignored with a one-time warning on backends without a num_workers parameter (e.g. LIBFABRIC).
    uint32_t numWorkers{0};
    /// Pin NIXL agent/backend initialization (and therefore spawned progress, listener, and UCX
    /// threads) to the host NUMA node local to the active CUDA device, intersected with the calling
    /// thread's current CPU affinity mask. Defaults to false so direct C++ callers and
    /// worker-managed affinity policies (TLLM_NUMA_AWARE_WORKER_AFFINITY) keep control of thread
    /// placement unless explicitly opted in.
    bool enableNumaAffinity{false};
    /// Optional explicit host NUMA node override when enableNumaAffinity is true. When unset, the
    /// agent auto-detects the host NUMA node closest to the active CUDA device.
    std::optional<int> numaNode{std::nullopt};
    /// Direct peer copy settings (NIXL agent only; other agents ignore them).
    DirectPeerCopyConfig directPeerCopy{};
};

class BaseTransferAgent
{
public:
    virtual ~BaseTransferAgent() = default;

    /// @brief Register a memory region.
    /// @param descs Describe the memory regions to be registered.
    virtual void registerMemory(RegisterDescs const& descs) = 0;

    /// @brief Unregister a memory region.
    /// @param descs Describe the memory regions to be unregistered.
    virtual void deregisterMemory(RegisterDescs const& descs) = 0;

    /// @brief Initialize and establish a connection with a remote agent.
    /// @param name Specify the name of the remote agent.
    /// @param agentDesc Provide the necessary communication details for connecting to the remote agent.
    virtual void loadRemoteAgent(std::string const& name, AgentDesc const& agentDesc) = 0;

    /// @brief Initialize and establish a connection with a remote agent.
    /// @param name Specify the name of the remote agent.
    /// @param connectionInfo Provide the necessary communication details for connecting to the remote agent.
    virtual void loadRemoteAgent(std::string const& name, ConnectionInfoType const& connectionInfo) = 0;

    /// @brief Invalidate a connection with a remote agent.
    /// @param name Specify the name of the remote agent.
    virtual void invalidateRemoteAgent(std::string const& name) = 0;

    /// @brief Fetch the descriptor of the local agent.
    /// @return The descriptor of the local agent.
    virtual AgentDesc getLocalAgentDesc() = 0;

    /// @brief Fetch the backend-specific connection information for the local agent.
    /// @return The local connection information. Optional AgentDesc metadata is not included.
    virtual ConnectionInfoType getLocalConnectionInfo() = 0;

    /// @brief Initiate the transfer by submitting the request.
    /// @param request Specify the transmission request.
    /// @return The status of the requests.
    [[nodiscard]] virtual std::unique_ptr<TransferStatus> submitTransferRequests(TransferRequest const& request) = 0;

    /// @brief Generate a notification, not bound to a transfer, e.g., for control.
    /// @param name Specify the name of the remote agent to which the information should be sent.
    /// @param syncMessage The data or message intended for synchronization.
    virtual void notifySyncMessage(std::string const& name, SyncMessage const& syncMessage) = 0;

    /// @brief Retrieve notification messages sent by other agents.
    /// @return A mapping from remote agent names to their respective notification messages.
    virtual std::unordered_map<std::string, std::vector<SyncMessage>> getNotifiedSyncMessages() = 0;

    /// @brief Check if metadata is available for a remote agent.
    /// @return Whether the metadata is available for a remote agent.
    virtual bool checkRemoteDescs(std::string const& name, MemoryDescs const& memoryDescs) = 0;
};

class BaseLoopbackAgent
{
public:
    virtual ~BaseLoopbackAgent() = default;
    virtual void executeLoopbackRequest(MemoryDescs const& memoryDescs, FileDescs const& fileDescs, bool isOffload) = 0;
};

/// @brief Promote the shared library containing this code (libtensorrt_llm.so) to the
/// process's global symbol scope. The KV cache transfer-agent wrapper libraries
/// (libtensorrt_llm_{nixl,ucx,mooncake}_wrapper.so) intentionally carry no DT_NEEDED on
/// libtensorrt_llm.so (the dependency would be circular) and resolve its symbols from the
/// global symbol table, while Python extension modules and their dependencies load with
/// RTLD_LOCAL. Idempotent; a no-op when the code is statically linked (e.g. unit tests).
void promoteHostLibraryToGlobalScope();

class DynLibLoader final
{
public:
    [[nodiscard]] static DynLibLoader& getInstance();

    [[nodiscard]] void* getHandle(std::string const& name);

    template <typename FunctionT>
    [[nodiscard]] FunctionT getFunctionPointer(std::string const& libName, std::string const& funcName)
    {
        void* handle = getHandle(libName);
        void* funcPtr = dlSym(handle, funcName.c_str());
        TLLM_CHECK_WITH_INFO(funcPtr, funcName + " function is not open correctly.");
        return reinterpret_cast<FunctionT>(funcPtr);
    }

    template <typename FunctionT>
    [[nodiscard]] FunctionT tryGetFunctionPointer(std::string const& libName, std::string const& funcName)
    {
        void* handle = getHandle(libName);
        void* funcPtr = dlSym(handle, funcName.c_str());
        return reinterpret_cast<FunctionT>(funcPtr);
    }

    ~DynLibLoader();

    DynLibLoader() = default;
    DynLibLoader(DynLibLoader const&) = delete;
    DynLibLoader& operator=(DynLibLoader const&) = delete;

private:
    [[nodiscard]] static void* dlSym(void* handle, char const* symbol);

    std::mutex mDllMutex;
    std::unordered_map<std::string, void*> mHandlers;
};

template <typename... Args>
[[nodiscard]] std::unique_ptr<BaseTransferAgent> makeTransferAgent(std::string const& backend, Args&&... args)
{
    if (backend == "nixl")
    {
        auto& loader = DynLibLoader::getInstance();
        using CreateNixlFuncType = std::unique_ptr<BaseTransferAgent> (*)(BaseAgentConfig const*);
        auto* func = loader.getFunctionPointer<CreateNixlFuncType>(
            "libtensorrt_llm_nixl_wrapper.so", "createNixlTransferAgent");
        return func(std::forward<Args>(args)...);
    }
    if (backend == "mooncake")
    {
        auto& loader = DynLibLoader::getInstance();
        using CreateMooncakeFuncType = std::unique_ptr<BaseTransferAgent> (*)(BaseAgentConfig const*);
        auto* func = loader.getFunctionPointer<CreateMooncakeFuncType>(
            "libtensorrt_llm_mooncake_wrapper.so", "createMooncakeTransferAgent");
        return func(std::forward<Args>(args)...);
    }
    TLLM_THROW("Unknown backend name.");
}

template <typename... Args>
[[nodiscard]] std::shared_ptr<BaseLoopbackAgent> makeLoopbackAgent(std::string const& backend, Args&&... args)
{
    if (backend == "nixl")
    {
        auto& loader = DynLibLoader::getInstance();
        using CreateNixlFuncType = std::shared_ptr<BaseLoopbackAgent> (*)(BaseAgentConfig const*);
        auto* func = loader.getFunctionPointer<CreateNixlFuncType>(
            "libtensorrt_llm_nixl_wrapper.so", "createNixlLoopbackAgent");
        return func(std::forward<Args>(args)...);
    }
    TLLM_THROW("Unknown backend name.");
}

using InitThreadLoggerWithoutCudaFn = bool (*)(int level, int rank) noexcept;

/// @brief Resolve the optional C-ABI helper exported by transfer-agent wrapper DSOs to initialize their
/// thread-local common::Logger on a helper thread without invoking CUDA APIs. Uses dlsym rather than a
/// BaseTransferAgent virtual method so older dlopen wrapper plugins remain ABI-compatible.
[[nodiscard]] inline InitThreadLoggerWithoutCudaFn tryGetTransferAgentHelperLoggerInit(std::string const& backend)
{
    auto& loader = DynLibLoader::getInstance();
    if (backend == "nixl")
    {
        return loader.tryGetFunctionPointer<InitThreadLoggerWithoutCudaFn>(
            "libtensorrt_llm_nixl_wrapper.so", "initNixlWrapperThreadLoggerWithoutCuda");
    }
    if (backend == "mooncake")
    {
        return loader.tryGetFunctionPointer<InitThreadLoggerWithoutCudaFn>(
            "libtensorrt_llm_mooncake_wrapper.so", "initMooncakeWrapperThreadLoggerWithoutCuda");
    }
    return nullptr;
}

} // namespace tensorrt_llm::executor::kv_cache
