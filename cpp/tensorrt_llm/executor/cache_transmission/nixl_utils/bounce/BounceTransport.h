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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceArena.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceConfig.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceMessage.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceToken.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceTransferPlan.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/ControlChannel.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/CreditScheduler.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/ExecPool.h"
#include "tensorrt_llm/executor/transferAgent.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <compare>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tensorrt_llm::executor::kv_cache
{
// The data plane: bounce posts its per-chunk RDMA writes through the agent's low-level
// postXferRequest / registerRegionImpl primitives (below the VMM splitter). It is also the authority
// on scatter destinations: a scatter writes only VRAM registered with it (lockRegisteredVram).
// Forward-declared so bounce headers stay independent of the NIXL headers; BounceTransport.cpp
// includes the real one.
class NixlTransferAgent;
} // namespace tensorrt_llm::executor::kv_cache

namespace tensorrt_llm::executor::kv_cache::bounce
{

// ============================================================================
// Bounce v2 reactor
// ----------------------------------------------------------------------------
// One BounceTransport per agent. Protocol progress is driven by ONE IO thread plus M scatter
// workers. submit() may also prepare eager gathers on application threads, so the sender request
// table, scheduler and shared resource pools provide their own synchronization.
//
//   BounceContext  — shared dependencies used by both roles: the injected
//                    channel/agent/arena/exec, one CreditScheduler, and sendGrants().
//   BounceSender   — the [S] role: submit() -> WANT, GRANT -> gather+write, ACK
//                    -> resolve. Owns the request table + sender-side orphan state.
//   BounceReceiver — the [R] role: WANT -> grant regions, DATA -> scatter, ACK.
//                    Owns the scatter workers + scatter job/done queues.
//   BounceTransport— the thin reactor: owns the three above + the IO thread, and
//                    routes control messages / drains to sender vs receiver.
//
// IO thread loop (primary owner of scheduler + sender request table; submit() may access both
// through their locks):
//   1. recv() one control message (short timeout) and dispatch it:
//        [S] GRANT(rid, credits)  -> attach credits to eager-gathered chunks or acquire a local
//                                    arena region + ExecCtx and launch gather. postWrite is deferred
//                                    to drainGatherReady() until both gather completion and credit
//                                    availability have been observed.
//        [S] ACK(rid, chunk, h)   -> releaseLocal() that chunk's region; acked++;
//                                    all acked -> resolve the request's future SUCCESS.
//        [R] WANT(rid, sizes[])   -> scheduler.onWant(peer:rid, sizes) -> send GRANT(s).
//        [R] DATA(rid, chunk, h, plan) -> enqueue a scatter job over region `h`.
//   2. poll every in-flight write (TransferStatus::wait(0)); on Done send DATA (data has
//      landed at the remote) and mark on-wire. THIS is why no notifMsg is needed.
//   3. drain scatter completions posted by workers: release receiver regions and re-GRANT.
//
// Scatter workers (receiver): pop a job, scatter region->dst via the kernel, synchronize the
// stream, send ACK immediately on success, then post bookkeeping completion to the IO thread.
//
// Sender requests are keyed by a monotonic rid; the receiver-side scheduler is keyed by
// "peer\x1f rid" so multiple concurrent requests from one peer are independent flows.
//
// Authorization: the control channel authenticates nothing, so every message carries tokens (see
// BounceMsgHeader). dispatch() accepts a WANT, DATA or cancel only with this agent's receive token,
// which this agent advertises only in the capability handshake inside its transfer-agent metadata,
// the metadata a standard NIXL writer needs to write this agent's registered memory. Each request has
// its own random request token: the receiver records it with the flow its WANT creates and requires it
// on the request's DATA and cancel, and the sender accepts a GRANT, ACK, NACK or DRAIN_ACK only with
// the token of the request it answers. A dropped message is logged by warnUnauthorized(). Nothing is
// encrypted, so whoever can observe the control network reads the tokens.
//
// Routes: a message that carries a peer's receive token goes only over the route that the peer's
// current handshake registration installed (BounceContext::sendToRegisteredPeer). Replies go over the
// route to the name the request's WANT claimed. While a receiver has no current registration for a
// sender (it never loaded the sender's metadata, forgot it, or failed to re-register it), the first
// WANT claiming the sender's name sets that route, so a holder of the receiver's receive token, who
// can already write the receiver through NIXL, can redirect the replies addressed to that sender,
// learn its request tokens and forge its replies. Whatever the receiver loaded, a holder of its
// receive token can also claim a request id before another sender uses it, so that sender's WANT is
// dropped as a duplicate and its request fails.
//
// Lifetime: submit() returns a shared_future<BounceResult>; it resolves SUCCESS on full ACK and
// FAILURE on transfer error, peer invalidation, shutdown, or request timeout. requestTimeoutMs must
// be > 0 (the config layer enforces this): abandoned-flow resolution and the receiver lease both
// hang off this timer, so disabling it would let a protocol-error flow hold wait() forever.
//
// The agent (data plane) & ControlChannel are injected (not owned) so the same reactor runs
// unchanged in tests and production (both over the real NIXL/zmq stack; failure tests subclass
// NixlTransferAgent and override postXferRequest to inject deterministic transfer faults, and
// lockRegisteredVram to observe or substitute the registered VRAM a scatter checks).
// ============================================================================

/// Why a bounce request resolved kFAILURE — carried inside the request's result future and
/// surfaced to the upper layer through TransferStatus::getLastStatusStr(); the bare kFAILURE
/// enum alone tells an operator nothing.
enum class BounceFailReason : std::uint8_t
{
    kNone = 0,
    kPlanRejected,      // request did not fit a transfer plan (submit-time TLLM_CHECK)
    kNoProgressTimeout, // no GRANT/ACK progress within requestTimeoutMs (peer unreachable/stalled)
    kPeerDropped,       // the peer is not registered with the request's receive token: never, or no longer
    kGatherFailed,      // gather kernel launch / event-record / async poll failure (CUDA error)
    kWriteFailed,       // the RDMA write reported failure (getXferStatus == failed)
    kProtocolError,     // GRANT mispair or plan overflow — the flow was abandoned
    kShutdown,          // transport shut down while the request was still pending
    kPeerNack,          // receiver reported it cannot complete the chunk/request (NACK)
};

[[nodiscard]] char const* toString(BounceFailReason reason);

struct BounceDrain
{
    std::promise<bool> completion;
    std::shared_future<bool> result{completion.get_future().share()};
};

/// Transfer outcome and, on failure, any remaining destination-drain evidence.
struct BounceResult
{
    TransferState state{TransferState::kFAILURE};
    BounceFailReason reason{BounceFailReason::kNone};
    bool remoteDrained{false};
    std::shared_ptr<BounceDrain> remoteDrain{};
};

/// One verified contiguous DEVICEMAP host-memory sub-slab (strictly within a single CUDA host
/// registration chunk) that BounceReceiver may scatter into. Adjacent cuMemHostRegister chunks
/// remain separate entries so scatters split at every registration boundary.
struct VerifiedDramSlab
{
    std::uint64_t lo{};
    std::uint64_t hi{};
    // Signed offset mapping a host virtual address in [lo, hi) to its GPU-accessible device alias
    // (devPtr = hostPtr + devDelta). Zero on UVA platforms where host and device pointers match.
    std::int64_t devDelta{};
};

/// Registered DEVICEMAP DRAM scatter destinations for BounceReceiver, complementing RegisteredVram
/// (which exclusively owns kVRAM destinations).
///
/// Concurrency and lifetime contract (mirrors RegisteredVram):
///   - Scatter workers hold ReadGuard across destination verification, DMA/kernel launch, and
///     stream synchronization.
///   - remove() / removeSlab() take an exclusive writer-preferring lock so deregisterMemory(kDRAM)
///     blocks until every already-admitted DRAM scatter finishes, and no new scatter can enter while
///     removal is waiting. If a prior DRAM scatter faulted and retained a fault pin, removal runs
///     cuCtxSynchronize() on the device context; if that sync also fails (sticky device fault),
///     removal logs a warning and returns fail-open so same-thread teardown can proceed.
///   - Unregistered host memory and non-DEVICEMAP host memory are never admitted.
class VerifiedDramRegistry
{
public:
    explicit VerifiedDramRegistry(int deviceId = 0) noexcept
        : mDeviceId(deviceId)
    {
    }

    class WriterPreferringLock
    {
    public:
        WriterPreferringLock();
        ~WriterPreferringLock();
        WriterPreferringLock(WriterPreferringLock const&) = delete;
        WriterPreferringLock& operator=(WriterPreferringLock const&) = delete;

        void lock_shared();
        void unlock_shared() noexcept;
        void lock();
        void unlock() noexcept;

    private:
        pthread_rwlock_t mLock{};
    };

    class ReadGuard
    {
    public:
        ReadGuard(VerifiedDramRegistry const& registry, std::shared_lock<WriterPreferringLock> lock) noexcept
            : mRegistry(&registry)
            , mLock(std::move(lock))
        {
        }

        ReadGuard(ReadGuard&&) noexcept = default;
        ReadGuard& operator=(ReadGuard&&) = delete;
        ReadGuard(ReadGuard const&) = delete;
        ReadGuard& operator=(ReadGuard const&) = delete;

        [[nodiscard]] bool empty() const noexcept
        {
            return mRegistry->mSlabs.empty();
        }

        [[nodiscard]] std::vector<VerifiedDramSlab> const& slabs() const noexcept
        {
            return mRegistry->mSlabs;
        }

        /// Return the slab covering `addr` (`lo <= addr < hi`), or nullptr if none covers it.
        /// Runs in O(log S) with zero allocations.
        [[nodiscard]] VerifiedDramSlab const* findCoveringSlab(std::uint64_t addr) const noexcept;

    private:
        VerifiedDramRegistry const* mRegistry{nullptr};
        std::shared_lock<WriterPreferringLock> mLock;
    };

    struct VerifiedRegistration
    {
        std::uint64_t addr{};
        std::size_t bytes{};
        std::vector<VerifiedDramSlab> subSlabs;
    };

    /// Verify every `kDRAM` descriptor in `descs` against `deviceId`'s CUDA primary context
    /// (restoring the caller's CUDA context on every exit) without acquiring the registry lock.
    /// Descriptors that fail DEVICEMAP verification are returned with an empty `subSlabs` vector
    /// so exact registration identities stay tracked on removal.
    [[nodiscard]] static std::vector<VerifiedRegistration> verify(RegisterDescs const& descs, int deviceId);

    /// Commit a pre-verified batch under the exclusive registry lock. Call snapshotSubSlabs()
    /// separately after arming rollback so an allocation failure while copying the snapshot cannot
    /// leave uncommitted state behind.
    void commitVerified(std::vector<VerifiedRegistration> verified);

    /// Verify and register every DEVICEMAP host-memory descriptor in `descs` (no-op unless
    /// `descs.getType() == MemoryType::kDRAM`). Plain host memory is not admitted.
    void add(RegisterDescs const& descs, int deviceId);

    /// Verify and register a single host-memory range `[addr, addr + len)` as DEVICEMAP DRAM,
    /// splitting at CUDA host registration boundaries. No-op if any sub-range is not DEVICEMAP.
    void addSlab(std::uint64_t addr, std::size_t len, int deviceId);

    /// Remove every `kDRAM` descriptor in `descs`, waiting for any in-flight scatter ReadGuard
    /// (and synchronizing the device if any fault pins exist), and return the updated sorted
    /// snapshot of verified sub-slabs.
    std::vector<VramRegionMeta> remove(RegisterDescs const& descs);

    /// Rollback helper: remove every `kDRAM` descriptor in `descs` without building a return
    /// snapshot or allocating heap storage. Never throws.
    void removeNoSnapshot(RegisterDescs const& descs) noexcept;

    /// Remove `[addr, addr + len)` (exact match decrements refcount; non-exact erases every
    /// overlapping registration), waiting for any in-flight scatter ReadGuard (and synchronizing
    /// the device if any fault pins exist).
    void removeSlab(std::uint64_t addr, std::size_t len);

    /// Record an unfenced/unproven DRAM scatter fault pin (lock-free, zero-allocation, noexcept).
    void addFaultPin() noexcept;

    /// Clear all fault pins after shutdown's cudaDeviceSynchronize proves the device idle.
    void clearFaultPins() noexcept;

    /// Snapshot the current sorted verified sub-slabs for metadata advertisement.
    [[nodiscard]] std::vector<VramRegionMeta> snapshotSubSlabs() const;

    [[nodiscard]] ReadGuard read() const;

    /// Active fault-pin count (tests).
    [[nodiscard]] std::size_t faultedPinCountForTest() const noexcept;

private:
    struct Registration
    {
        std::uint64_t addr{};
        std::size_t bytes{};
        auto operator<=>(Registration const&) const = default;
    };

    struct RegistrationEntry
    {
        std::size_t count{0};
        std::vector<VerifiedDramSlab> subSlabs;
    };

    void drainFaultPinsOnDevice();
    void eraseLocked(std::uint64_t addr, std::size_t len);
    void rebuildSlabsLocked();
    [[nodiscard]] std::vector<VramRegionMeta> snapshotSubSlabsLocked() const;

    int mDeviceId{0};
    mutable WriterPreferringLock mLock;
    std::map<Registration, RegistrationEntry> mRegistrations;
    std::vector<VerifiedDramSlab> mSlabs;
    mutable std::mutex mDrainMu;
    std::atomic<std::size_t> mFaultedPins{0};
};

/// Shared dependencies used by both roles. Holds the injected channel/agent/arena/exec (borrowed,
/// not owned), the one CreditScheduler that carves the shared arena for both roles, sendGrants(), the
/// peer registrations that gate every message carrying a receive token, and the count of messages
/// dropped for a wrong token. Owned by value by BounceTransport and referenced by the sender and
/// receiver. Individual mutable collaborators provide their own synchronization; the immutable arena
/// lookup helpers require none.
class BounceContext
{
public:
    BounceContext(std::string selfName, BounceConfig cfg, int deviceId, ControlChannel* channel,
        NixlTransferAgent& agent, BounceArena* arena, ExecPool* exec)
        : selfName(std::move(selfName))
        , cfg(cfg)
        , deviceId(deviceId)
        , agent(agent)
        , arena(arena)
        , exec(exec)
        , scheduler(arena->baseAddr(), cfg.arenaSizeBytes, cfg.arenaAllocationGranularityBytes,
              cfg.maxInflightChunksPerRequest)
        , mChannel(channel)
    {
        // Receiver drain mode must give up well before the request timeout so a silent peer cannot
        // stall every other flow for the full lease + quarantine (see CreditScheduler::mDrainTimeout).
        scheduler.setDrainTimeout(std::chrono::milliseconds(std::max(1, cfg.requestTimeoutMs / 2)));
    }

    BounceContext(BounceContext const&) = delete;
    BounceContext& operator=(BounceContext const&) = delete;

    /// Split a scheduler GRANT batch (keyed by flow id "peer<sep>rid") back to (peer, rid) and send a
    /// GRANT control message, carrying the flow's request token, to each peer. Used by BOTH roles (the
    /// receiver grants incoming regions; the sender's releaseLocal/reclaim can free arena bytes that
    /// re-grant a waiting remote flow).
    void sendGrants(std::vector<Grant> const& grants);

    /// Count a message of `type` dropped for a missing or wrong token and log the 1st, 2nd, 4th, ...
    /// one with `reason`. Does not name the sender, whose identity is only what the message claims.
    void warnUnauthorized(BounceMsgType type, char const* reason);

    /// Send a GRANT, ACK, NACK or DRAIN_ACK, which carry no receive token, over `peer`'s route.
    void sendReply(std::string const& peer, std::string const& blob)
    {
        mChannel->sendTo(peer, blob);
    }

    [[nodiscard]] std::string localEndpoint() const
    {
        return mChannel->localEndpoint();
    }

    /// Wait up to `timeoutMs` for one control message (ControlChannel::recv). IO thread only.
    [[nodiscard]] bool receive(std::string& peer, std::string& blob, int timeoutMs)
    {
        return mChannel->recv(peer, blob, timeoutMs);
    }

    /// Register `peer` with `receiveToken`, replacing its route (whatever installed it) with one to
    /// `endpoint`. On a false return or a throw from the channel the peer is left unregistered and
    /// without a route.
    bool registerPeer(std::string const& peer, std::string const& endpoint, ReceiveToken const& receiveToken);

    /// Drop `peer`'s registration and route.
    void unregisterPeer(std::string const& peer);

    /// Add a route to `peer` for messages that carry no receive token, unless it already has one: the
    /// reverse path a WANT bootstraps. It never replaces a route, and it never makes `peer`
    /// registered. May throw on an invalid endpoint, like ControlChannel::addPeer.
    bool addReplyRoute(std::string const& peer, std::string const& endpoint);

    /// `peer`'s receive token while it is registered.
    [[nodiscard]] std::optional<ReceiveToken> registeredReceiveToken(std::string const& peer) const;

    /// Send `blob`, which carries `receiveToken`, to `peer` only if `peer` is registered with that
    /// receive token. Returns whether it was sent.
    bool sendToRegisteredPeer(std::string const& peer, ReceiveToken const& receiveToken, std::string const& blob);

    std::string selfName;
    BounceConfig cfg;
    int deviceId{};
    NixlTransferAgent& agent;  // data plane (postXferRequest) + scatter-destination authority (lockRegisteredVram)
    BounceArena* arena{};      // ONE shared data buffer: receiver grants + local gather both carve regions from it
    ExecPool* exec{};          // gather/scatter exec contexts (streams/scratch), borrowed per kernel
    CreditScheduler scheduler; // shared region allocator; internally synchronized
    std::atomic<bool> stop{false};
    std::atomic<bool> loggedDmaGather{false};
    std::atomic<bool> loggedDmaScatter{false};
    std::atomic<bool> warnedDmaFallback{false};
    std::atomic<std::uint64_t> dmaCopyOps{0};

private:
    ControlChannel* mChannel{};
    std::atomic<std::uint64_t> mUnauthorizedMessages{0}; // see warnUnauthorized
    // Exclusive for route changes; shared across a token-carrying send's registration check and send.
    mutable std::shared_mutex mPeerMu;
    std::unordered_map<std::string, ReceiveToken> mPeerReceiveTokens; // the registered peers
};

/// Receiver role ([R]): WANT -> grant regions, DATA -> scatter into the caller's KV, then ACK. Owns
/// the M scatter workers and the IO<->worker job/done queues. Protocol handlers run on the IO
/// thread; start/wake/join are lifecycle calls made by the owner.
class BounceReceiver
{
public:
    explicit BounceReceiver(BounceContext& ctx);

    /// Launch the scatter workers (call once after construction, before the IO loop starts).
    void startWorkers();
    /// Wake workers so they observe ctx.stop and exit (notify; call before joinWorkers()).
    void wake();
    /// Join the scatter workers (call during shutdown after wake()).
    void joinWorkers();

    void onWant(std::string const& peer, BounceMsgHeader const& h, std::string const& blob);
    void onData(std::string const& peer, BounceMsgHeader const& h, std::string const& blob, bool dstIsDram = false);
    /// Release any destination fault pins retained after an unfenced/unproven scatter failure.
    /// Called only after shutdown's cudaDeviceSynchronize proves the device idle.
    void releaseFaultedPins();
    /// Retain one DRAM fault pin as if a DRAM scatter failed synchronization (tests).
    void retainFaultedDramPinForTest();
    /// Drain scatter bookkeeping completions posted by workers, release regions, and re-grant newly
    /// available space. Successful workers have already sent ACK. Returns true if any were drained.
    bool drainScatterDone();
    /// A peer is gone: reclaim every receiver-side flow of that peer (deferring regions a worker is
    /// still reading, quarantining regions the peer may still be RDMA-writing) and drop its
    /// not-yet-started scatter jobs.
    void forget(std::string const& peer);

    /// Time-driven reclamation (IO thread, called from tick()): reclaim flows the scheduler reports
    /// idle beyond cfg.receiverFlowTimeoutMs — a dead/unreachable sender emits neither DATA nor a
    /// cancel, so without this its granted regions leak forever — and return quarantined regions to
    /// the arena once their cfg.quarantineMs deadline passes (scheduler.reapQuarantine).
    void checkTimeouts();

    /// True while any scatter is enqueued-or-running (drives the IO loop's 0ms busy-poll).
    [[nodiscard]] bool busy() const
    {
        return !mScattering.empty();
    }

    /// Order every later scatter on `stream` (BounceConfig::scatterOnOrderStream): the copy is
    /// enqueued on that stream, so it runs strictly between the work queued there before and after
    /// it. nullptr restores the private copy streams. Returns false (and changes nothing) when the
    /// knob is off or the stream belongs to another device. When it returns, no worker can still
    /// enqueue on the previously set stream, so the caller may then begin a stream capture on it.
    /// Thread-safe.
    bool setOrderStream(cudaStream_t stream);

    /// Scatters that ran on the order stream (tests).
    [[nodiscard]] std::uint64_t orderedScatterCount() const noexcept
    {
        return mOrderedScatters.load(std::memory_order_relaxed);
    }

    /// Scatters that ran on the copy engines (tests).
    [[nodiscard]] std::uint64_t copyEngineScatterCount() const noexcept
    {
        return mCopyEngineScatters.load(std::memory_order_relaxed);
    }

    /// Verified DEVICEMAP DRAM destination registry owned by this receiver.
    [[nodiscard]] std::shared_ptr<VerifiedDramRegistry> verifiedDramRegistry() const noexcept
    {
        return mDramRegistry;
    }

    /// Register a DEVICEMAP host-memory range as an authorized scatter destination.
    void registerVerifiedDramSlab(std::uint64_t addr, std::size_t len)
    {
        mDramRegistry->addSlab(addr, len, mCtx.deviceId);
    }

    /// Remove a previously registered DEVICEMAP host-memory scatter destination, waiting for any
    /// in-flight scatter to complete before returning.
    void deregisterVerifiedDramSlab(std::uint64_t addr, std::size_t len)
    {
        mDramRegistry->removeSlab(addr, len);
    }

private:
    struct ScatterJob
    {
        std::string key; // "peer\x1f rid"
        std::string peer;
        std::uint64_t rid{};
        std::uint32_t chunkIdx{};
        RequestToken requestToken{}; // the flow's request token, echoed in the ACK or NACK
        std::uint64_t offset{};      // receiver arena region offset (the granted region handle) to scatter from
        std::uint64_t regionBytes{}; // byte size of the buddy block backing `offset` (bounds scatter reads)
        bool dstIsDram{false};       // true for kDATA_DRAM (verified DEVICEMAP DRAM tier only)
        std::vector<BounceScatterRun> entries;
        std::uint64_t nvtxQueue{0};  // NVTX span: enqueued on the IO thread -> dequeued by a worker
    };

    struct ScatterDone
    {
        std::string key;
        std::uint64_t offset{};   // receiver arena region offset freed once scattered
        bool destinationDrained{true};
        bool retireRegion{false}; // true on unproven scatter fault: clear mScattering but never re-grant region
    };

    /// An empty WANT for `key`. Dropped unless it carries the flow's request token (carriesFlowToken).
    /// Otherwise reclaims the flow and, when `peer` has a reply route or bootstrapReplyRoute adds one to
    /// `endpoint`, queues a DRAIN_ACK with the cancel's request token for when no queued or running
    /// scatter of the flow remains (acknowledgeDrained, which sends nothing once a scatter's drain went
    /// unproven). A cancel for an untracked flow reclaims nothing and is handled the same way.
    void onCancel(
        std::string const& peer, BounceMsgHeader const& h, std::string const& key, std::string const& endpoint);
    /// True when the scheduler does not track `key` or tracks it with `h`'s request token; otherwise
    /// warns, and the caller drops the message.
    [[nodiscard]] bool carriesFlowToken(std::string const& key, BounceMsgHeader const& h);
    /// Whether `peer` has a reply route, adding one to `endpoint` unless it has one
    /// (BounceContext::addReplyRoute). Never throws: an endpoint the channel rejects is logged and
    /// yields false.
    [[nodiscard]] bool bootstrapReplyRoute(std::string const& peer, std::string const& endpoint);
    /// The set of incoming regions currently scattering — the `busy` set passed to the scheduler's
    /// reclaim calls so a region a worker is still reading is deferred, not re-granted.
    std::unordered_set<std::uint64_t> scatteringRegions() const;
    /// Shared reclaim bookkeeping (cancel / peer loss / lease expiry): run `reclaim` with the
    /// currently-scattering regions as the busy set, send the resulting grants, and flag every
    /// deferred region orphaned in mScattering so drainScatterDone frees it on completion.
    void reclaimAndFlagDeferred(
        std::function<std::vector<Grant>(std::unordered_set<std::uint64_t> const&, std::vector<std::uint64_t>&)> const&
            reclaim);
    void acknowledgeDrained(std::string const& key);
    void scatterWorkerLoop();
    /// Launch a prepared scatter plan (worker thread). Enqueues on the order stream when one is set,
    /// the knob is on and the stream is not capturing, then records ctx->event there (`eventRecorded`);
    /// otherwise launches on ctx->stream. `launchStream` reports the stream used. On a failure after
    /// work may have been enqueued on the order stream, that stream is drained before returning so
    /// the caller can release the region and plan buffers. With `orderUnavailable`, a scatter that finds
    /// no usable order stream launches nothing: it sets `*orderUnavailable` and returns cudaErrorNotReady
    /// so the caller can take the copy engines instead of a kernel on ctx->stream.
    [[nodiscard]] cudaError_t launchScatter(
        ExecCtx* ctx, std::size_t n, cudaStream_t& launchStream, bool& eventRecorded, bool* orderUnavailable = nullptr);
    /// Exception recovery for one scatter job (worker thread): release a still-held exec context,
    /// Record a lock-free DRAM fault pin before dropping `dram` so deregistration synchronizes the
    /// device before returning without holding the registry rwlock. Never allocates or throws.
    void retainFaultedDramPin(std::optional<VerifiedDramRegistry::ReadGuard>& dram) noexcept;
    /// NACK unless an ACK or NACK was already attempted, and push the ScatterDone unless already pushed
    /// or device completion is unproven.
    void recoverScatterJob(ScatterJob const& job, ExecCtx* ctx, cudaStream_t launchStream, bool eventRecorded,
        bool acked, bool nackSent, bool donePushed, bool destinationDrained,
        std::optional<VerifiedDramRegistry::ReadGuard>& dram, char const* what);
    /// Waits for a launched scatter: on ctx->event when it was recorded on the order stream, else on
    /// `launchStream`.
    [[nodiscard]] static cudaError_t waitScatter(ExecCtx* ctx, cudaStream_t launchStream, bool eventRecorded);

    BounceContext& mCtx;
    std::vector<std::thread> mWorkers;

    // scatter job queue (IO thread -> workers)
    std::mutex mJobMu;
    std::condition_variable mJobCv;
    std::deque<ScatterJob> mJobs;

    // scatter completion queue (workers -> IO thread)
    std::mutex mDoneMu;
    std::deque<ScatterDone> mDone;

    // Every incoming region with a scatter job enqueued-or-running, mapped to whether its flow was
    // reclaimed (cancel / lease expiry / peer gone) mid-scatter (orphaned == true). Touched only by the
    // IO thread (onData / onCancel / checkTimeouts / drainScatterDone / forget) so it needs no lock.
    // Membership stops every reclaim (cancel, lease expiry, forget) from re-granting an incoming region
    // a worker is still reading; the orphaned flag decides whether drainScatterDone frees the region
    // via freeOrphanRegion (flow already gone) or onScatterDone (normal completion).
    struct ActiveScatter
    {
        std::string key;
        bool orphaned{false};
    };

    std::unordered_map<std::uint64_t, ActiveScatter> mScattering;
    // Arena offsets permanently retired after an unproven scatter fault (kept out of mScattering so
    // the IO reactor does not busy-spin, but still passed as busy on flow reclaim so never re-granted).
    std::unordered_set<std::uint64_t> mRetiredRegions;

    // A cancel's DRAIN_ACK, sent once none of its flow's scatters is queued or running (not sent once a
    // drain went unproven).
    struct DrainAck
    {
        std::string peer;
        std::uint64_t rid{};
        RequestToken requestToken{};
    };

    // Keyed by flow id, one per cancel: a later cancel of the flow, which may carry another request
    // token once the flow is reclaimed, never replaces an earlier cancel's DRAIN_ACK.
    std::unordered_multimap<std::string, DrainAck> mDrainAcks;
    bool mScatterDrainUnproven{false};

    std::chrono::steady_clock::time_point mNextSweep{}; // checkTimeouts() throttle (IO-thread-only)
    // Order stream for scatters (setOrderStream). mOrderMu is held across the capture check, the
    // launch and the event record, so clearing the stream waits for any enqueue in progress.
    std::mutex mOrderMu;
    cudaStream_t mOrderStream{nullptr};
    std::atomic<bool> mWarnedCaptureFallback{false};
    std::atomic<std::uint64_t> mOrderedScatters{0};
    std::atomic<std::uint64_t> mCopyEngineScatters{0};
    std::atomic<bool> mWarnedCopyEngineFallback{false};
    std::shared_ptr<VerifiedDramRegistry> mDramRegistry;
};

/// Sender role ([S]): submit() announces a WRITE via WANT; GRANT -> gather into a local arena region
/// + RDMA-write; ACK -> resolve the chunk; all chunks ACKed -> resolve the request SUCCESS. Owns the
/// request table + the sender-side deferred-cleanup state. All methods except submit() run on the IO
/// thread; submit() is called from app threads and is mutex-guarded against the IO thread.
class BounceSender
{
public:
    explicit BounceSender(BounceContext& ctx);

    /// See BounceTransport::submit. Chunks are cut to cfg.maxChunkSizeBytes.
    [[nodiscard]] std::shared_future<BounceResult> submit(
        TransferDescs const& srcDescs, TransferDescs const& dstDescs, std::string const& peer);

    void onGrant(std::string const& peer, BounceMsgHeader const& h, std::string const& blob);
    void onAck(std::string const& peer, BounceMsgHeader const& h);
    void onDrainAck(std::string const& peer, BounceMsgHeader const& h);
    /// The receiver reported it cannot complete a chunk/request: fail the request now (kPeerNack)
    /// instead of waiting out requestTimeoutMs. Unknown / wrong-peer NACKs are dropped like ACKs.
    void onNack(std::string const& peer, BounceMsgHeader const& h);
    /// Issue the RDMA write for any chunk whose gather kernel has now completed (poll ctx->event,
    /// non-blocking). Decouples the IO thread from gather latency on a shared GPU. Returns true if it
    /// posted a write (or failed a request) this pass — used to drive the IO loop's idle backoff.
    bool drainGatherReady();
    bool pollSenderHandles();
    /// Free local regions whose failed request still had an RDMA write in flight, once that write
    /// reaches a terminal state (so the NIC is done reading the source). Returns true if any freed.
    bool drainOrphanLocal();
    /// Free the staging regions of failed requests whose gather may still be running, once their exec
    /// stream is idle (non-blocking cudaStreamQuery), and return the exec context. Returns true if
    /// any freed. Keeps failRequest off the GPU: the IO thread never blocks on a stream sync.
    bool drainOrphanGather();
    /// Retry parked credits for every request (called on the IO loop after ACKs free regions).
    void drainPendingPosts();
    /// Fail requests that have made no progress within requestTimeoutMs (e.g. peer never granted).
    void checkTimeouts();
    /// A peer is gone: fail any in-flight request targeting it so its wait() returns.
    void forget(std::string const& peer);
    /// Shutdown: fail every still-pending request, wait (bounded) for in-flight outbound writes to
    /// reach a terminal state so the NIC is done reading the arena before it is freed, then release
    /// each write's TransferStatus handle and return the parked gathers' exec contexts. Recycles no
    /// regions (all are left to arena destruction) and sends no grants. Called after the IO/workers
    /// are joined and local CUDA work has been synced (`deviceDrained` reports whether the CUDA sync
    /// succeeded).
    void failAll(bool deviceDrained = true);

    /// True while a local gather region is held or an orphaned write/gather/failure is still pending
    /// (drives the IO loop's 0ms busy-poll). Called on the IO thread.
    [[nodiscard]] bool busy() const
    {
        return mCtx.scheduler.localHeldCount() > 0 || !mOrphanLocal.empty() || !mOrphanGather.empty()
            || !mPendingFailures.empty();
    }

private:
    // A chunk's transfer state — the per-chunk view of the sender Request state machine.
    // Linear progression Gathering -> Gathered -> Writing -> Sent, with two off-ramps: GatherFailed
    // (a gather whose launch/event-record failed) and DataRefused (a finished write whose DATA could not
    // be sent).
    // With eager gather a chunk may sit in Gathered while its credit (GRANT) is still in flight;
    // the write posts once BOTH the gather event has signalled AND the credit is attached.
    enum class PostState
    {
        Gathering,    // gather kernel launched + event recorded; write deferred until the event signals
        GatherFailed, // gather launch / event-record failed -> drainGatherReady fails the request
                      // (an unrecorded event queries as "complete", so its event must NOT be trusted)
        Gathered,     // gather event signalled, exec ctx returned; waiting for the credit (eager gather)
        Writing,      // gather done; RDMA write issued (xfer valid); polling getXferStatus
        Sent,         // getXferStatus==Done -> DATA emitted; xfer released; awaiting ACK
        DataRefused,  // write done, but its DATA was refused (the peer was forgotten or re-registered):
                      // the receiver never scatters it, and the request fails at once
    };

    struct Posted
    {
        std::uint32_t chunkIdx{};
        std::uint64_t localOffset{};          // shared-arena region held for gather/write until ACK (OUTGOING_HELD)
        ExecCtx* ctx{nullptr};                // gather exec context, borrowed while the gather runs (until Gathered)
        std::unique_ptr<TransferStatus> xfer; // in-flight RDMA write (set once state == Writing;
                                              // nullptr after release, or if the post itself failed)
        std::uint64_t remoteHandle{};         // receiver's region handle (its arena offset); echoed in DATA
        // Remote write target (from the GRANT), kept so postWrite can be issued LATER — after the
        // gather kernel completes — instead of blocking the IO thread on cudaStreamSynchronize.
        // The gather may be delayed behind unrelated GPU work (shared device), so we never sync;
        // drainGatherReady() polls ctx->event and posts the write only when the gather is done.
        // With eager gather these fields are filled in later, by attachCredits() (hasCredit==true).
        std::uint64_t remoteAddr{};
        std::uint32_t remoteDevId{};
        std::uint32_t writeBytes{};
        bool hasCredit{false}; // remote fields valid; a Gathered chunk without it waits in place
        PostState state{PostState::Gathering};
        // Cross-thread NVTX spans for this chunk's async legs (0 == none; ended on failure paths too).
        std::uint64_t nvtxGather{0};  // gather launched -> event signaled (in-flight incl. GPU queueing)
        std::uint64_t nvtxWrite{0};   // RDMA write posted -> poll terminal
        std::uint64_t nvtxAckWait{0}; // DATA sent -> ACK received
    };

    struct Request
    {
        std::string peer;
        ReceiveToken receiveToken{}; // the peer's receive token, carried by WANT, DATA and the cancel
        RequestToken requestToken{}; // drawn at submit; every message of the request carries it
        std::uint32_t numChunks{};
        BounceTransferPlan plan;
        std::uint32_t nextPost{0};
        // Credits are granted strictly in chunk order (the receiver serves the WANT size list
        // FIFO), so credit k always belongs to chunk k. Chunks [0, nextCredit) have consumed their
        // credit (attached to a Posted, or popped at gather-launch time); pendingCredits.front()
        // is chunk `nextCredit`'s credit.
        std::uint32_t nextCredit{0};
        std::uint32_t acked{0};
        std::vector<Posted> posted;
        // Credits granted by the receiver but not yet consumed: either their chunk's gather couldn't
        // start (no gather region / exec context free — the shared arena is used across peers and can
        // be oversubscribed) or, with eager gather, the chunk posted before its GRANT arrived and the
        // credit is about to be attached. The IO thread NEVER blocks on acquire; it parks the credit
        // here and retries each loop iteration as ACKs free regions. FIFO: paired with chunks in order.
        std::deque<BounceCreditEntry> pendingCredits;
        std::shared_ptr<std::promise<BounceResult>> promise;
        // Set by the abandon sites (GRANT mispair / plan overflow): the request then dies through
        // the timeout path, but failRequest reports THIS more specific cause instead.
        BounceFailReason abandonReason{BounceFailReason::kNone};
        // Last time this request made forward progress (granted+posted a chunk, or got an ACK).
        // A request stuck with no progress for requestTimeoutMs (e.g. the peer never GRANTs because
        // it is unreachable / not bounce-ready) is failed rather than hanging wait() forever.
        std::chrono::steady_clock::time_point lastProgress;
        // Cross-thread NVTX spans (0 == none; ended on failure paths too).
        std::uint64_t nvtxReq{0};       // submit -> promise resolved
        std::uint64_t nvtxGrantWait{0}; // WANT sent -> first GRANT arrives
        // Pipeline-starvation spans (can open/close several times per request, one range per period):
        std::uint64_t nvtxCreditStarved{0}; // every credit consumed, chunks left -> next GRANT (onGrant ends)
        std::uint64_t nvtxArenaStarved{0};  // credits parked: no local region / exec ctx -> parked credits drain
    };

    // Regions of a FAILED request whose RDMA write was still in flight (state == Writing).
    // The NIC may still be reading the source region, so recycling is deferred until the write reaches
    // a terminal state — drainOrphanLocal() polls and only then releases the xfer handle + returns the
    // region. IO-thread-only (no lock). (xfer handle, arena offset).
    struct OrphanLocal
    {
        std::unique_ptr<TransferStatus> xfer;
        std::uint64_t offset{};
        std::uint64_t rid{};
        std::chrono::steady_clock::time_point since{}; // when the write was orphaned (age for the stall warning)
        bool warned{false};                            // stall WARNING already emitted once
    };

    // Staging regions of a FAILED request whose gather may still be running (state == Gathering, or
    // GatherFailed — a failed cudaEventRecord after a successful launch still leaves a kernel on the
    // stream). A held ExecCtx stream carries only this chunk's work, so recycling is deferred until
    // cudaStreamQuery(ctx->stream) is no longer NotReady — drainOrphanGather() polls it (non-blocking)
    // and only then returns the exec context + region. Parking (instead of a cudaStreamSynchronize in
    // failRequest) keeps the IO thread off the GPU on the NACK path. A never-completing gather keeps
    // busy() true (0 ms poll with the 50 us backoff) until process exit. It also pins one of the
    // copy_stream_count ExecCtxs permanently; copy_stream_count such parks make tryAcquire() fail for
    // every request and surface as requestTimeoutMs failures. IO-thread-only (no lock).
    struct OrphanGather
    {
        ExecCtx* ctx{nullptr};
        std::uint64_t localOffset{};
        std::uint64_t rid{};
        std::chrono::steady_clock::time_point since{}; // when the gather was orphaned (age for the stall warning)
        bool warned{false};                            // stall WARNING already emitted once
    };

    /// GRANT-mispair guard shared by attachCredits()/pumpRequest(): a credit smaller than its chunk
    /// would make the RDMA write overflow the granted region into an adjacent flow's region on the
    /// peer. On a mispair it abandons the flow (kProtocolError) and returns true — the caller stops
    /// consuming credits and pumpRequest ignores the request from then on, so checkTimeouts fails it
    /// within one requestTimeoutMs of its pre-abandon in-flight chunks draining. Caller MUST hold
    /// mReqMu.
    [[nodiscard]] bool abandonOnCreditMispair(
        std::uint64_t rid, Request& req, std::uint32_t chunkIdx, std::uint64_t packedBytes, std::uint32_t creditLen);
    /// Attach parked credits to already-posted chunks (eager gather posted them credit-less), in
    /// strict chunk order, promoting their staging regions out of the eager budget. Also flags the
    /// protocol anomalies (credit/chunk size mispair -> abandon flow; over-grant -> drop extras).
    /// Caller MUST hold mReqMu.
    void attachCredits(std::uint64_t rid, Request& req);
    /// Launch gathers for as many not-yet-posted chunks as resources allow (non-blocking): with a
    /// parked credit when available, else eagerly (cfg.enableEagerGather, capped by the per-request
    /// in-flight limit and the scheduler's eager budget). Stops when the arena/ExecPool is empty
    /// (rest parked/retried).
    /// Caller MUST hold mReqMu. Runs attachCredits() first so credit pairing stays in chunk order.
    void pumpRequest(std::uint64_t rid, Request& req);
    /// True when `h`, received from `from`, carries `requestToken` and `from` is `requestPeer`: the
    /// token and the peer of the request it answers. Otherwise warns, and the caller drops the message.
    [[nodiscard]] bool acceptsReply(std::string const& requestPeer, RequestToken const& requestToken,
        std::string const& from, BounceMsgHeader const& h);
    /// Resolve `rid` to kFAILURE, recording `reason` (unless a more specific one was tagged earlier)
    /// and logging ONE warning with the request's progress context — the single choke point that
    /// keeps every failure mode observable. See the body for the region-recycling rules.
    void failRequest(std::uint64_t rid, Request& req, BounceFailReason reason);

    BounceContext& mCtx;

    // request table (IO thread + submit() from app threads)
    std::mutex mReqMu;
    std::unordered_map<std::uint64_t, Request> mRequests;
    std::atomic<std::uint64_t> mNextRid{1};

    std::vector<OrphanLocal> mOrphanLocal;
    std::vector<OrphanGather> mOrphanGather;

    // A failed request's cancel (empty WANT) must be DEFERRED while any of its RDMA writes are still
    // in flight: those writes are landing on the RECEIVER's regions, and an early cancel would let the
    // receiver reclaim + re-grant those regions under the in-flight write -> cross-node corruption.
    // drainOrphanLocal() sends the cancel once the flow's last in-flight write reaches terminal.
    // Keyed by rid. IO-thread-only.
    struct PendingCancel
    {
        std::string peer;
        ReceiveToken receiveToken{};
        RequestToken requestToken{};
    };

    std::unordered_map<std::uint64_t, PendingCancel> mPendingCancel;

    void sendCancel(std::uint64_t rid, PendingCancel const& cancel);

    struct PendingDrain
    {
        std::string peer;
        RequestToken requestToken{}; // the failed request's token, which its DRAIN_ACK must carry
        std::weak_ptr<BounceDrain> drain;
    };

    std::unordered_map<std::uint64_t, PendingDrain> mAwaitingDrain;

    // Failed requests that still have one or more active gather streams parked in mOrphanGather.
    // The promise resolves once every parked gather stream for `rid` is quiescent, fails a sticky
    // sync (retiring its exec context and staging region; the gather only reads source VRAM), or
    // runs during shutdown after device drain. Keyed by rid. IO-thread-only.
    struct PendingFailure
    {
        std::shared_ptr<std::promise<BounceResult>> promise;
        BounceResult result;
        std::size_t pendingGathers{0};
    };

    std::unordered_map<std::uint64_t, PendingFailure> mPendingFailures;
};

/// The thin reactor: owns the shared context, the sender + receiver, and the IO thread. Routes each
/// control message to the right role and drives both roles' per-loop drains. One per agent.
class BounceTransport
{
public:
    /// @param arena ONE shared data buffer serving BOTH roles: receiver (remote senders' RDMA-write
    /// targets, granted as variable regions by the scheduler) and sender (local gather staging, via
    /// acquireLocal). The caller must already have NIXL-registered it with `agent`.
    /// @param exec the gather/scatter execution contexts (streams/scratch) borrowed for the
    /// duration of one kernel. `channel`/`agent`/`arena`/`exec` are borrowed for the transport's
    /// lifetime. (Most disagg agents are sender-only OR receiver-only, so a single arena avoids
    /// wasting a second one.)
    BounceTransport(std::string selfName, BounceConfig cfg, int deviceId, ControlChannel* channel,
        NixlTransferAgent& agent, BounceArena* arena, ExecPool* exec);
    ~BounceTransport();

    BounceTransport(BounceTransport const&) = delete;
    BounceTransport& operator=(BounceTransport const&) = delete;

    /// This agent's capability handshake, encoded for AgentDesc: control endpoint and receive token
    /// plus the fields a peer validates before engaging bounce (wire version, control kind, effective
    /// chunk cap and request timeout). Usable arena capacity is included for diagnostics. Thread-safe
    /// because post-construction state is immutable.
    [[nodiscard]] std::string localHandshakeBlob() const;

    /// Validate a peer's handshake blob (from its AgentDesc) and, when compatible, register the
    /// peer with its receive token and a route to its endpoint (BounceContext::registerPeer).
    /// Compatibility is STRICT equality of wireVersion, controlKind, requestTimeoutMs and the
    /// effective maxChunkSizeBytes — both sides advertise post-clamp values, so equality also
    /// guarantees every chunk fits the peer's arena and scatter scratch. Registration replaces the
    /// previous registration and any route to the name, since a peer may be reloaded under its name
    /// with other settings; an empty, unreadable or incompatible blob unregisters the peer and
    /// returns false, so the caller keeps it on the standard per-desc NIXL path. Thread-safe.
    bool registerPeerHandshake(std::string const& peer, std::string const& blob);

    /// Did `peer` pass registerPeerHandshake (and not get forgotten since)? Gates the agent's
    /// bounce fast path so we never WANT a peer that cannot answer. Thread-safe.
    [[nodiscard]] bool hasPeerHandshake(std::string const& peer) const;

    /// A peer is gone (NixlTransferAgent::invalidateRemoteAgent). Drop its registration and route
    /// synchronously, so nothing carrying its receive token is sent from then on, then queue
    /// receiver-credit reclamation and sender-request failure for the IO thread. A fresh
    /// loadRemoteAgent must validate a new handshake.
    void forgetPeer(std::string const& peer);

    /// Submit a WRITE of (src -> dst) descriptors to `peer`. Returns a future that resolves
    /// {kSUCCESS} once every chunk is scattered+ACKed, or {kFAILURE, reason} on error/shutdown.
    /// Every dst descriptor must lie in VRAM or DEVICEMAP DRAM that `peer` registered through
    /// NixlTransferAgent::registerMemory; otherwise the peer NACKs and the future resolves kFAILURE.
    /// Resolves kFAILURE (kPeerDropped) at once when `peer` is not registered, or was forgotten or
    /// re-registered since submit read its receive token. An empty plan resolves kSUCCESS and a plan
    /// that cannot be built kFAILURE (kPlanRejected), registered or not.
    [[nodiscard]] std::shared_future<BounceResult> submit(
        TransferDescs const& srcDescs, TransferDescs const& dstDescs, std::string const& peer)
    {
        return mSender.submit(srcDescs, dstDescs, peer);
    }

    /// This side's EFFECTIVE per-chunk cap: cfg.maxChunkSizeBytes AFTER the constructor's clamp to
    /// half the usable arena capacity (or the full usable capacity on a single-block arena).
    /// Advertised in the capability handshake; bounce engages toward a peer only when both sides
    /// advertise the SAME value (see NixlTransferAgent::loadRemoteAgent), which also guarantees our
    /// chunks fit the peer's arena and scatter scratch.
    [[nodiscard]] std::size_t maxChunkSizeBytes() const
    {
        return mCtx.cfg.maxChunkSizeBytes;
    }

    /// Pre-half-arena-clamp single-descriptor VRAM admission cap: min(configured maxChunkSizeBytes,
    /// usable arena capacity, UINT32_MAX). Descriptors up to this cap are split internally by
    /// BounceTransferPlan at maxChunkSizeBytes(), preserving single-descriptor VRAM eligibility on
    /// matched small arenas while keeping non-power-of-two arena fallback intact.
    [[nodiscard]] std::size_t vramDescriptorCapBytes() const noexcept
    {
        return mVramDescriptorCapBytes;
    }

    /// Enqueue receive scatters on `stream` (see BounceReceiver::setOrderStream). Thread-safe.
    bool setScatterOrderStream(cudaStream_t stream)
    {
        return mReceiver.setOrderStream(stream);
    }

    [[nodiscard]] std::uint64_t orderedScatterCount() const noexcept
    {
        return mReceiver.orderedScatterCount();
    }

    [[nodiscard]] std::uint64_t copyEngineScatterCount() const noexcept
    {
        return mReceiver.copyEngineScatterCount();
    }

    /// Number of gather or host-scatter launches executed via cuMemcpyBatchAsync DMA (tests).
    [[nodiscard]] std::uint64_t dmaCopyOps() const noexcept
    {
        return mCtx.dmaCopyOps.load(std::memory_order_relaxed);
    }

    /// Verified DEVICEMAP DRAM destination registry owned by this transport's receiver.
    [[nodiscard]] std::shared_ptr<VerifiedDramRegistry> verifiedDramRegistry() const noexcept
    {
        return mReceiver.verifiedDramRegistry();
    }

    /// Register a DEVICEMAP host-memory range as an authorized scatter destination.
    void registerVerifiedDramSlab(std::uint64_t addr, std::size_t len)
    {
        mReceiver.registerVerifiedDramSlab(addr, len);
    }

    /// Remove a previously registered DEVICEMAP host-memory scatter destination, waiting for any
    /// in-flight scatter to complete before returning.
    void deregisterVerifiedDramSlab(std::uint64_t addr, std::size_t len)
    {
        mReceiver.deregisterVerifiedDramSlab(addr, len);
    }

    /// Retain one DRAM fault pin as if a DRAM scatter failed synchronization (tests).
    void retainFaultedDramPinForTest()
    {
        mReceiver.retainFaultedDramPinForTest();
    }

    /// Stop threads, fail any in-flight requests, and join. Idempotent.
    void shutdown();

private:
    void ioLoop();
    /// One reactor pass (recv+dispatch, drains, timeouts). `peer`/`blob` are caller-owned scratch
    /// buffers reused across ticks. Runs inside ioLoop()'s exception boundary.
    void tick(std::string& peer, std::string& blob);
    void dispatch(std::string const& peer, std::string const& blob);
    /// `peer`'s handshake decoded from `blob` when bounce can be used with it; otherwise logs why
    /// not and returns nullopt.
    [[nodiscard]] std::optional<BounceHandshake> compatibleHandshake(
        std::string const& peer, std::string const& blob) const;
    /// Apply queued forgetPeer() requests on the IO thread (reclaim receiver credits + fail
    /// sender requests to the gone peer).
    void drainForgets();

    BounceContext mCtx; // declared first: sender/receiver hold a reference to it
    BounceReceiver mReceiver;
    BounceSender mSender;
    std::size_t mVramDescriptorCapBytes{0};
    // Every WANT, DATA and cancel to this agent must carry it; advertised only in the handshake.
    ReceiveToken const mReceiveToken{ReceiveToken::random()};

    std::thread mIoThread;
    // IO-loop idle backoff: consecutive "busy poll but nothing happened" iterations. When in-flight
    // work exists (so the poll timeout is 0ms) but a gather is stalled behind unrelated GPU kernels,
    // the loop would otherwise spin a core at 100% on cudaEventQuery. After a threshold of no-progress
    // spins we sleep briefly. Reset on any control message or forward progress. IO-thread-only.
    std::uint32_t mIdleSpins{0};

    // forgetPeer() requests queued from app threads -> applied on the IO thread
    std::mutex mForgetMu;
    std::vector<std::string> mForgetPeers;
};

} // namespace tensorrt_llm::executor::kv_cache::bounce
