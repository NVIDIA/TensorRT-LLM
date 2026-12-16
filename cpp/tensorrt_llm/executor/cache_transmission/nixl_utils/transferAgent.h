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

#pragma once

#include "nixl.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/directPeerCopy.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/registeredVram.h"
#include "tensorrt_llm/executor/transferAgent.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace tensorrt_llm::executor::kv_cache
{

namespace bounce
{
// Pimpl holding the bounce v2 transport + its arena/exec pool/control channel. The full definition
// lives in the .cpp: the real one under TLLM_BOUNCE_V2 (set when libzmq is found, independent of
// ENABLE_UCX), an empty struct otherwise; the member below is always present so the
// NixlTransferAgent layout is identical across all translation units.
struct NixlBounceState;

/// Why NixlTransferAgent::shouldUseBounce declined a request (bounce enabled + built). `!mBounce`
/// is "disabled", not a rejection, and is not counted. Order is the evaluation order of the gate.
enum class BounceRejectReason : std::uint8_t
{
    kNotWrite,
    kNotVram,
    kSyncMessage,
    kNoPeerHandshake,
    kDescriptorCount,
    kSourceDevice,
    kDescriptorShape,
    kAverageDescriptorSize,
    kCount
};
} // namespace bounce

struct NixlHelper
{
    [[nodiscard]] static nixl_mem_t convert(MemoryType type);
    [[nodiscard]] static nixlBasicDesc convert(MemoryDesc const& desc);
    [[nodiscard]] static nixl_reg_dlist_t convertRegDlist(RegisterDescs const& descs);
    [[nodiscard]] static nixl_reg_dlist_t convertRegDlist(FileDescs const& descs);
    [[nodiscard]] static nixl_xfer_op_t convert(TransferOp const& op);
    [[nodiscard]] static nixl_xfer_dlist_t convertXferDist(TransferDescs const& descs);
    [[nodiscard]] static nixl_xfer_dlist_t convertXferDist(FileDescs const& descs);
    static void posixGpuToFileFallback(MemoryDescs const& memoryDesc, FileDescs const& fileDescs);
    static void posixFileToGpuFallback(MemoryDescs const& memoryDesc, FileDescs const& fileDescs);
};

class NixlTransferStatus final : public TransferStatus
{
public:
    NixlTransferStatus(std::weak_ptr<nixlAgent> agent, nixlXferReqH* handle);
    ~NixlTransferStatus() noexcept override;

    NixlTransferStatus(NixlTransferStatus const&) = delete;
    NixlTransferStatus& operator=(NixlTransferStatus const&) = delete;
    NixlTransferStatus(NixlTransferStatus&&) = delete;
    NixlTransferStatus& operator=(NixlTransferStatus&&) = delete;

    [[nodiscard]] bool isCompleted() const override;

    [[nodiscard]] TransferState wait(int64_t timeout_ms = -1) const override;

    [[nodiscard]] int getLastStatus() const noexcept;
    [[nodiscard]] std::string getLastStatusStr() const override;

    [[nodiscard]] bool release() override;

private:
    [[nodiscard]] nixl_status_t queryStatus() const;

    // weak_ptr so the status outliving the owning agent is safe (lock() returns null after reset).
    std::weak_ptr<nixlAgent> mWeakAgent;
    nixlXferReqH* mHandle{};
    mutable std::atomic<int> mLastStatus{0};
    bool const mSynchronizeHandleAccess;
    mutable std::mutex mHandleMutex;
};

// Not `final`: the low-level virtuals below (postXferRequest / registerRegionImpl / lockRegisteredVram)
// are the test seam — bounce failure tests subclass this agent and override them to inject transfer
// faults or to observe and substitute the registered VRAM a scatter checks.
class NixlTransferAgent : public BaseTransferAgent
{
public:
    static std::string normalizeBackend(std::string const& backend);
    /// Parse a Linux sysfs cpulist string (e.g. "0-35,72-107") into sorted unique CPU IDs.
    /// Returns an empty vector on empty or malformed input.
    [[nodiscard]] static std::vector<int> parseCpuList(std::string_view cpuList);

    NixlTransferAgent(BaseAgentConfig const& config);
    ~NixlTransferAgent();

    /// Close public admission, then synchronously release NIXL agent / UCX / prog_thread.
    /// Concurrent and repeated calls wait for teardown and are idempotent.
    void shutdown() noexcept;

    void registerMemory(RegisterDescs const& descs) override;

    /// Throws once shutdown() has begun. The range then stays registered, and bounce scatters drained by
    /// shutdown() may still write it, until shutdown() returns.
    void deregisterMemory(RegisterDescs const& descs) override;

    void loadRemoteAgent(std::string const& name, AgentDesc const& agentDesc) override;

    AgentDesc getLocalAgentDesc() override;

    void invalidateRemoteAgent(std::string const& name) override;

    [[nodiscard]] std::unique_ptr<TransferStatus> submitTransferRequests(TransferRequest const& request) override;

    // ---- Low-level transfer primitives (below the VMM splitter) -------------------------------
    // submitTransferRequests() = bounce fork + VMM split/coalesce + postXferRequest(). The bounce
    // transport calls these directly: its remote address comes from a credit (already final, no
    // VMM resolution) and its per-chunk cadence cannot afford the full public path. Virtual so
    // bounce failure tests can inject deterministic transfer faults.

    /// Post one transfer whose descriptors are already FINAL device addresses (no VMM splitting,
    /// no bounce fork). Returns nullptr on submission failure (logged) instead of aborting.
    /// Takes no agent lock: safe from the bounce IO thread, which is joined before agent teardown.
    [[nodiscard]] virtual std::unique_ptr<TransferStatus> postXferRequest(TransferOp op, TransferDescs const& srcDescs,
        TransferDescs const& dstDescs, std::string const& remoteName, std::optional<SyncMessage> const& syncMessage);

    /// Register/deregister one raw device range with NIXL, WITHOUT the VMM split or the AgentDesc
    /// VRAM-region bookkeeping (the bounce arena must not enter the splitter's region maps).
    [[nodiscard]] virtual bool registerRegionImpl(void* base, std::size_t bytes, int deviceId);
    virtual void deregisterRegionImpl(void* base, std::size_t bytes, int deviceId);

    nixl_opt_args_t* getExtraParams() noexcept
    {
        return &mExtraParams;
    }

    /// Shared access to the VRAM registered through registerMemory, the only memory a bounce scatter may
    /// write. registerMemory records a range only after NIXL registered it, and deregisterMemory forgets
    /// it, waiting for every guard, before NIXL deregisters it, so a scatter whose destination check runs
    /// after the removal NACKs. Virtual so tests can observe or substitute what a scatter reads.
    [[nodiscard]] virtual RegisteredVram::ReadGuard lockRegisteredVram() const
    {
        return mRegisteredVram.read();
    }

    void notifySyncMessage(std::string const& name, SyncMessage const& syncMessage) override;

    [[nodiscard]] std::unordered_map<std::string, std::vector<SyncMessage>> getNotifiedSyncMessages() override;

    ConnectionInfoType getLocalConnectionInfo() override;

    void loadRemoteAgent(std::string const& name, ConnectionInfoType const& connectionInfo) override;

    bool checkRemoteDescs(std::string const& name, MemoryDescs const& memoryDescs) override;

    /// Whether the bounce v2 transport is active on this agent (built + enabled + init succeeded).
    /// Programmatic alternative to grepping logs (deployment checks and tests).
    [[nodiscard]] bool isBounceEnabled() const noexcept
    {
        return mBounce != nullptr;
    }

    /// Enqueue bounce receive scatters on the CUDA stream `stream` (a cudaStream_t passed as an
    /// integer handle; 0 restores the private copy streams), so each scatter runs between the model
    /// forwards queued on that stream instead of concurrently with them. Returns whether the stream is
    /// now in effect: false when bounce is inactive, the scatter_on_order_stream knob is off, or the
    /// stream belongs to another device. After shutdown is requested, waits for exclusive lifecycle access
    /// and reports the live receiver's result or false after transport removal, not transfer retirement.
    bool setScatterOrderStream(std::uintptr_t stream);

    [[nodiscard]] bool peerSupportsBounce(std::string const& name) const;

    /// Number of transfer requests routed to the bounce fast path so far.
    [[nodiscard]] std::uint64_t getBounceSubmitCount() const noexcept
    {
        return mBounceSubmitCount.load(std::memory_order_relaxed);
    }

    /// snake_case name of a reject reason (also the key of the Python `bounce_reject_counts` dict).
    [[nodiscard]] static char const* bounceRejectReasonName(bounce::BounceRejectReason reason) noexcept;

    /// Number of transfer requests shouldUseBounce declined (all reasons) while bounce was enabled.
    [[nodiscard]] std::uint64_t getBounceRejectCount() const noexcept
    {
        std::uint64_t total = 0;
        for (auto const& c : mBounceRejectCounts)
        {
            total += c.load(std::memory_order_relaxed);
        }
        return total;
    }

    /// Per-reason rejection counts, indexed by bounce::BounceRejectReason.
    [[nodiscard]] std::array<std::uint64_t, static_cast<std::size_t>(bounce::BounceRejectReason::kCount)>
    getBounceRejectCounts() const noexcept
    {
        std::array<std::uint64_t, static_cast<std::size_t>(bounce::BounceRejectReason::kCount)> out{};
        for (std::size_t i = 0; i < out.size(); ++i)
        {
            out[i] = mBounceRejectCounts[i].load(std::memory_order_relaxed);
        }
        return out;
    }

    /// Effective NIXL progress thread event-wait delay in microseconds (nixlAgentConfig::pthrDelay).
    [[nodiscard]] uint64_t getProgressThreadDelayUs() const noexcept
    {
        return mProgressThreadDelayUs;
    }

    /// Effective number of shared UCX workers configured on this agent (after accounting for
    /// dedicated num_threads workers in NIXL's UCX plugin), or 0 when the active backend does not
    /// expose a num_workers parameter (e.g. LIBFABRIC).
    [[nodiscard]] uint32_t getNumWorkers() const noexcept
    {
        return mNumWorkers;
    }

    /// Effective host NUMA node applied during agent/backend initialization, if any.
    [[nodiscard]] std::optional<int> getNumaNode() const noexcept
    {
        return mNumaNode;
    }

    /// Descriptor count passed to postXferRequest by the most recent submitTransferRequests call
    /// after VMM splitting and VRAM/DRAM coalescing (programmatic observability for tests).
    [[nodiscard]] std::size_t getLastSubmittedDescCount() const noexcept
    {
        return mLastSubmittedDescCount.load(std::memory_order_relaxed);
    }

    /// How long shutdown() waits for in-flight direct peer copies.
    static constexpr std::chrono::milliseconds kDirectPeerCopyShutdownTimeout{5000};

    [[nodiscard]] bool isDirectPeerCopyEnabled() const noexcept
    {
        return mDirectPeerCopy != nullptr;
    }

    /// Test observability hook: true when direct peer copy is off, or when the last quiesce or shutdown proved every
    /// direct copy complete.
    [[nodiscard]] bool isDirectPeerCopyQuiesced() const
    {
        return mDirectPeerCopy == nullptr || mDirectPeerCopy->isQuiesced();
    }

    /// Stop direct peer copy for good and wait up to `timeoutMs` for the copies in flight; unmap nothing. Later
    /// requests use bounce or NIXL. Call it once, at shutdown, before the local KV memory is freed. True when direct
    /// peer copy is off or every copy is proven complete.
    [[nodiscard]] bool quiesceDirectPeerCopy(int64_t timeoutMs);

    /// Direct peer copy counters (all zero when it is off).
    [[nodiscard]] direct::DirectPeerCopyStats getDirectPeerCopyStats() const;

    /// Test observability hook: true when direct peer copy has mapped every region that `name` exports.
    [[nodiscard]] bool isDirectPeerCopyPeerReady(std::string const& name) const;

private:
    /// Counts requests admitted by shouldUseBounce (see getBounceSubmitCount).
    std::atomic<std::uint64_t> mBounceSubmitCount{0};
    /// Per-reason rejections by shouldUseBounce; mBounceRejectWarned makes the first one per reason
    /// a WARNING (later ones are DEBUG). Present in every build so the bindings always link.
    /// mutable: bumped from the const admission gate (observability only, not logical state).
    mutable std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(bounce::BounceRejectReason::kCount)>
        mBounceRejectCounts{};
    mutable std::array<std::atomic<bool>, static_cast<std::size_t>(bounce::BounceRejectReason::kCount)>
        mBounceRejectWarned{};

    // shared_ptr so outstanding NixlTransferStatus (via weak_ptr) can detect agent reset.
    std::shared_ptr<nixlAgent> mRawAgent;
    nixlBackendH* mRawBackend{};
    nixl_opt_args_t mExtraParams;
    std::string mName;
    std::string mAddress;
    int mRank{0};
    int mWorldSize{1};
    uint64_t mProgressThreadDelayUs{0};
    uint32_t mNumWorkers{1};
    std::optional<int> mNumaNode{std::nullopt};
    std::atomic<std::size_t> mLastSubmittedDescCount{0};
    std::atomic<bool> mShutdown{false}; //!< Admission is closed; only !mRawAgent under mLock proves teardown complete.

    /// Serializes (a) wrapper-map mutations vs reads and (b) drain-on-shutdown.
    /// Writers (register/deregister/load/invalidate/shutdown) take unique_lock;
    /// public readers check mShutdown before shared_lock and recheck while locked.
    /// Stream setters use unique_lock after intent; capability queries can refuse without locking.
    mutable std::shared_mutex mLock;

    /// Local VMM region info (from registerMemory). Keyed by local virtual address.
    VramRegionMap mLocalVramRegionInfo;

    /// See lockRegisteredVram(). Never accessed while mLock is held, so waiting for the scatters in
    /// flight blocks no agent call other than registerMemory and deregisterMemory.
    RegisteredVram mRegisteredVram;

    /// Held by registerMemory and deregisterMemory across both the NIXL call and the mRegisteredVram
    /// update, so a racing pair cannot interleave them and leave a range recorded that NIXL no longer
    /// has registered. Taken by nothing else; mLock and mRegisteredVram are acquired under it.
    std::mutex mRegistrationMutex;

    /// Remote VMM region info (from loadRemoteAgent). Keyed by {agentName → {addr → info}}.
    /// Per-agent maps because different remote agents may have overlapping virtual addresses.
    std::unordered_map<std::string, VramRegionMap> mRemoteVramRegionInfo;

    /// Local registered DRAM regions (from registerMemory) for registration-bounded DRAM coalescing.
    VramRegionMap mLocalDramRegionInfo;

    /// Remote registered DRAM regions (from loadRemoteAgent). Keyed by {agentName → {addr → info}}.
    std::unordered_map<std::string, VramRegionMap> mRemoteDramRegionInfo;

    /// Bounce v2 transport (opt-in via CacheTransceiverConfig.kv_cache_bounce_size_mb > 0). Null
    /// unless enabled & built; when null the agent behaves exactly as before. See the design overview
    /// at the top of bounce/BounceTransport.h.
    std::unique_ptr<bounce::NixlBounceState> mBounce;

    /// Direct peer copy (opt-in via BaseAgentConfig::directPeerCopy). Null when off or unavailable; the agent then
    /// behaves exactly as without it. Requests try it before bounce and NIXL.
    std::unique_ptr<direct::DirectPeerCopy> mDirectPeerCopy;

    /// Create mDirectPeerCopy when the configuration enables it.
    void maybeInitDirectPeerCopy(DirectPeerCopyConfig const& config);

    /// Lazily create the bounce transport (ctor, before any metadata exchange) when enabled.
    /// @param agentBufferSizeMb bounce buffer size in MiB from BaseAgentConfig; 0 keeps bounce disabled.
    /// @param bounceParams expert knobs from BaseAgentConfig, layered over the
    /// TRTLLM_NIXL_BOUNCE_* env fallback (dict > env > default).
    void maybeInitBounce(
        std::size_t agentBufferSizeMb, std::unordered_map<std::string, std::string> const& bounceParams);
    /// Pure admission gate: nullopt when the request is eligible for the bounce fast path, else why not.
    [[nodiscard]] std::optional<bounce::BounceRejectReason> bounceRejectReason(TransferRequest const& request) const;
    /// bounceRejectReason() plus rejection accounting (counter + first-occurrence WARNING).
    [[nodiscard]] bool shouldUseBounce(TransferRequest const& request) const;
};

class NixlLoopbackAgent final : public BaseLoopbackAgent
{
public:
    NixlLoopbackAgent(BaseAgentConfig const& config);
    ~NixlLoopbackAgent() override;

    /// Synchronously release the NIXL agent. Idempotent; drains in-flight requests.
    void shutdown() noexcept;

    virtual void executeLoopbackRequest(
        MemoryDescs const& memoryDescs, FileDescs const& fileDescs, bool isOffload) override;

private:
    int registerMemory(MemoryDescs const& descs);
    int deregisterMemory(MemoryDescs const& descs);
    int registerFiles(FileDescs const& descs);
    int deregisterFiles(FileDescs const& descs);

    [[nodiscard]] std::unique_ptr<TransferStatus> submitLoopbackRequests(
        MemoryDescs const& memoryDescs, FileDescs const& filedescs, bool isOffload);

    std::shared_ptr<nixlAgent> mRawAgent;
    std::string mName;
    std::atomic<bool> mShutdown{false};
    /// Drain-on-shutdown: executeLoopbackRequest takes shared_lock; shutdown takes unique_lock.
    mutable std::shared_mutex mLock;
};

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type-c-linkage"
#endif

extern "C"
{
    [[nodiscard]] std::unique_ptr<BaseTransferAgent> createNixlTransferAgent(BaseAgentConfig const* config);
}

extern "C"
{
    [[nodiscard]] std::shared_ptr<BaseLoopbackAgent> createNixlLoopbackAgent(BaseAgentConfig const* config);
}

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

} // namespace tensorrt_llm::executor::kv_cache
