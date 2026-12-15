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

#include "tensorrt_llm/executor/transferAgent.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

namespace tensorrt_llm::executor::kv_cache
{

//! Lifecycle state of a remote peer's asynchronous Fabric handle import.
enum class PeerFabricState : std::uint8_t
{
    kNone,      //!< No Fabric metadata loaded or peer was forgotten.
    kImporting, //!< Background worker is importing handles; writes fall back to NIXL.
    kPublished, //!< Imported mappings are published and ready for Fabric D2D writes.
    kFailed,    //!< Import failed for the latest blob; not retried until next load.
};

//! One validated remote VMM chunk decoded from a PXF2 fabric-region blob.
struct ParsedFabricChunk
{
    std::uint64_t remoteBase{0};
    std::uint64_t size{0};
    std::uint8_t handle[sizeof(CUmemFabricHandle)]{};
};

//! Validated header and sorted, non-overlapping chunks decoded from a PXF2 fabric-region blob.
struct ParsedFabricBlob
{
    std::int32_t deviceId{0};
    std::vector<ParsedFabricChunk> chunks;
};

//! Validate and parse a PXF2 serialized fabric-region blob without making any CUDA calls.
//! When `granularity > 0`, also requires every chunk size to be a multiple of `granularity`.
//! Returns true and populates `out` if and only if the header, length, ordering, and bounds are valid.
[[nodiscard]] bool parseFabricBlob(
    std::string const& blob, ParsedFabricBlob& out, std::size_t granularity = 0) noexcept;

//! Injectable CUDA driver API table used by PostXferFabricTransport.
//! Defaults to `realOps()` in production; tests may supply a fake table to drive failure branches deterministically.
struct CudaDriverOps
{
    CUresult (*init)(unsigned int flags){nullptr};
    CUresult (*driverGetVersion)(int* driverVersion){nullptr};
    CUresult (*getErrorName)(CUresult error, char const** pStr){nullptr};
    CUresult (*deviceGet)(CUdevice* device, int ordinal){nullptr};
    CUresult (*deviceGetAttribute)(int* pi, CUdevice_attribute attrib, CUdevice dev){nullptr};
    CUresult (*devicePrimaryCtxRetain)(CUcontext* pctx, CUdevice dev){nullptr};
    CUresult (*devicePrimaryCtxRelease)(CUdevice dev){nullptr};
    CUresult (*ctxGetCurrent)(CUcontext* pctx){nullptr};
    CUresult (*ctxSetCurrent)(CUcontext ctx){nullptr};
    CUresult (*streamCreate)(CUstream* phStream, unsigned int flags){nullptr};
    CUresult (*streamDestroy)(CUstream hStream){nullptr};
    CUresult (*streamSynchronize)(CUstream hStream){nullptr};
    CUresult (*eventCreate)(CUevent* phEvent, unsigned int flags){nullptr};
    CUresult (*eventDestroy)(CUevent hEvent){nullptr};
    CUresult (*eventRecord)(CUevent hEvent, CUstream hStream){nullptr};
    CUresult (*eventQuery)(CUevent hEvent){nullptr};
    CUresult (*pointerGetAttribute)(void* data, CUpointer_attribute attribute, CUdeviceptr ptr){nullptr};
    CUresult (*memGetAddressRange)(CUdeviceptr* pbase, std::size_t* psize, CUdeviceptr dptr){nullptr};
    CUresult (*memRetainAllocationHandle)(CUmemGenericAllocationHandle* handle, void* addr){nullptr};
    CUresult (*memGetAllocationGranularity)(
        std::size_t* granularity, CUmemAllocationProp const* prop, CUmemAllocationGranularity_flags option){nullptr};
    CUresult (*memCreate)(CUmemGenericAllocationHandle* handle, std::size_t size, CUmemAllocationProp const* prop,
        unsigned long long flags){nullptr};
    CUresult (*memExportToShareableHandle)(void* shareableHandle, CUmemGenericAllocationHandle handle,
        CUmemAllocationHandleType handleType, unsigned long long flags){nullptr};
    CUresult (*memImportFromShareableHandle)(
        CUmemGenericAllocationHandle* handle, void* osHandle, CUmemAllocationHandleType shHandleType){nullptr};
    CUresult (*memAddressReserve)(
        CUdeviceptr* ptr, std::size_t size, std::size_t alignment, CUdeviceptr addr, unsigned long long flags){nullptr};
    CUresult (*memAddressFree)(CUdeviceptr ptr, std::size_t size){nullptr};
    CUresult (*memMap)(CUdeviceptr ptr, std::size_t size, std::size_t offset, CUmemGenericAllocationHandle handle,
        unsigned long long flags){nullptr};
    CUresult (*memUnmap)(CUdeviceptr ptr, std::size_t size){nullptr};
    CUresult (*memSetAccess)(CUdeviceptr ptr, std::size_t size, CUmemAccessDesc const* desc, std::size_t count){
        nullptr};
    CUresult (*memRelease)(CUmemGenericAllocationHandle handle){nullptr};
    CUresult (*launchBatchCopy)(
        CUdeviceptr* dsts, CUdeviceptr* srcs, std::size_t* sizes, std::size_t count, CUstream stream){nullptr};
    //! Optional test hook invoked by the worker right after acquiring the worker mutex and
    //! before acquiring `mStateMutex` during peer import publication. Unused (nullptr) in production.
    void (*onBeforeImportPublishLock)(){nullptr};
    //! Optional test hook invoked by `startWorker()` right before creating the background thread.
    //! Returning false simulates thread-creation failure. Unused (nullptr) in production.
    bool (*onBeforeWorkerStart)(){nullptr};

    //! Return the process-wide table backed by the real CUDA 13.0+ driver API.
    [[nodiscard]] static CudaDriverOps const& realOps() noexcept;
};

//! Per-agent opt-in MNNVL Fabric batched D2D transport over cuMemcpyBatchAsync.
//! Peer handle import, deferred unmap, and async failure drains run on a transport-owned
//! background thread so `loadRemoteAgent`, `invalidateRemoteAgent`, and sender `release()`
//! never stall active transfers under agent locks.
class PostXferFabricTransport final : public std::enable_shared_from_this<PostXferFabricTransport>
{
public:
    //! Probe whether `deviceId` supports CUDA 13.0+ cuMemcpyBatchAsync and CU_MEM_HANDLE_TYPE_FABRIC
    //! export/import round-trip. Populates `failureReason` when returning false.
    [[nodiscard]] static bool probeFabricSupport(
        int deviceId, std::string& failureReason, CudaDriverOps const* ops = nullptr);

    //! Probe fabric support, retain the device primary context, create a non-blocking copy stream,
    //! and start the background import/reaper thread. Returns nullptr on any failure.
    [[nodiscard]] static std::shared_ptr<PostXferFabricTransport> tryCreate(std::string agentName, int deviceId,
        CudaDriverOps const* ops = nullptr, std::int64_t workerShutdownTimeoutMs = 5000);

    //! Shut down the transport, stopping the worker thread and releasing resources if drained.
    ~PostXferFabricTransport() noexcept;
    PostXferFabricTransport(PostXferFabricTransport const&) = delete;
    PostXferFabricTransport& operator=(PostXferFabricTransport const&) = delete;

    //! Idempotently fence new submissions, request the background worker to cancel pending imports
    //! and drain the copy stream within the bounded grace (`mWorkerShutdownTimeoutMs`), probe
    //! copy-stream quiescence non-blockingly via the shutdown fence event, and release all peer
    //! mappings and events once quiescence is proven (even if the worker had to be detached; the
    //! primary context stays retained until the worker thread actually exits).
    void shutdown() noexcept;

    //! Inspect newly registered local VRAM regions and record those backed by CUDA VMM allocations
    //! (both single-chunk and multi-chunk) as eligible Fabric D2D write sources.
    //! Allocation failures fail closed to standard NIXL without throwing.
    void registerLocalRegions(VramRegionMap const& regions) noexcept;

    //! Remove deregistered local VRAM base addresses from the eligible VMM source map.
    void deregisterLocalRegions(std::vector<std::uint64_t> const& bases) noexcept;

    //! Export all local fabric-exportable VMM chunks covered by `localRegions` as a PXF2 blob.
    //! Non-VMM or non-local regions are skipped individually with a warning.
    [[nodiscard]] std::string exportLocalRegions(VramRegionMap const& localRegions);

    //! Non-blockingly schedule background import of `peerName`'s PXF2 fabric blob and registered
    //! VRAM bounds. Never runs CUDA handle imports or stream synchronization on the caller thread.
    //! If `blob` is identical to an already published peer, updates registered bounds in-place.
    //! Allocation failures detach any stale mapping, leave the peer retryable, and fail closed to
    //! standard NIXL without throwing.
    void enqueueImportPeer(std::string const& peerName, std::string const& blob,
        std::vector<VramRegionMeta> const& registeredRegions) noexcept;

    //! Cancel any pending import for `peerName` and detach its published mapping for deferred unmap
    //! once in-flight copies on the copy stream are proven complete.
    void forgetPeer(std::string const& peerName) noexcept;

    //! Return true if and only if `peerName` currently has a published Fabric mapping ready for writes.
    [[nodiscard]] bool hasPeer(std::string const& peerName) const;

    //! Return the current asynchronous import state of `peerName`.
    [[nodiscard]] PeerFabricState getPeerState(std::string const& peerName) const;

    //! Attempt to submit a notification-free VRAM-to-VRAM write over cuMemcpyBatchAsync.
    //! Contract: returning `nullptr` guarantees nothing remains in flight on the copy stream for this
    //! request and the caller must fall back to standard NIXL. Returning a non-null `TransferStatus`
    //! transfers completion and quiescence ownership to the caller (never fall back to NIXL).
    [[nodiscard]] std::unique_ptr<TransferStatus> trySubmitWrite(
        std::string const& peerName, TransferDescs const& srcDescs, TransferDescs const& dstDescs);

    //! Number of Fabric D2D write batches submitted successfully.
    [[nodiscard]] std::uint64_t getSubmitCount() const noexcept;

    //! Number of eligible notification-free VRAM-to-VRAM writes that fell back to standard NIXL.
    [[nodiscard]] std::uint64_t getFallbackCount() const noexcept;

    //! Total payload bytes submitted through the Fabric D2D path on successful batches.
    [[nodiscard]] std::uint64_t getTotalBytes() const noexcept;

    //! Query a completion event owned by this transport.
    [[nodiscard]] CUresult queryEvent(CUevent event) const noexcept;

    //! Return a completed event to the event pool (or destroy it when the pool is full).
    void returnEvent(CUevent event) noexcept;

    //! Retire an event whose status object was destroyed before completion was confirmed.
    void retireInFlightEvent(CUevent event) noexcept;

    //! Non-blocking post-shutdown quiescence check using the transport's shutdown fence event.
    //! Never calls `cuStreamSynchronize` on the caller thread. Returns true once every batch
    //! launched prior to `shutdown()` is proven complete on `mCopyStream`, and immediately
    //! releases any retained peer mappings, events, copy stream, and primary context (if the
    //! worker has exited).
    [[nodiscard]] bool checkShutdownQuiesced() noexcept;

    //! Non-blockingly request the background worker to drain `mCopyStream` up to at least `targetSeq`.
    //! Must never be called while holding `mStateMutex`.
    void requestAsyncDrain(std::uint64_t targetSeq) noexcept;

    //! Non-blocking check whether all copy-stream submissions through `seq` have been proven drained.
    [[nodiscard]] bool isSeqDrained(std::uint64_t seq) const noexcept;

    //! True once `shutdown()` has been initiated (new submissions are fenced).
    [[nodiscard]] bool isShutdown() const noexcept;

    //! True only once `shutdown()` (or a later post-shutdown quiescence check / worker drain) has
    //! proven the copy stream drained.
    [[nodiscard]] bool isStreamDrained() const noexcept;

    //! True once the background worker thread has finished executing `workerLoop`.
    [[nodiscard]] bool isWorkerExited() const noexcept;

    //! Number of detached peer mappings still awaiting copy-stream quiescence before unmap.
    [[nodiscard]] std::size_t pendingDetachedPeerCount() const noexcept;

private:
    struct PeerTable;
    struct WorkerContext;

    PostXferFabricTransport(std::string agentName, int deviceId, CUdevice cuDevice, CUcontext cuContext,
        CUstream copyStream, CUevent shutdownFenceEvent, CudaDriverOps const* ops,
        std::int64_t workerShutdownTimeoutMs);

    void startWorker();
    static void workerLoop(
        std::weak_ptr<PostXferFabricTransport> weakSelf, std::shared_ptr<WorkerContext> ctx) noexcept;
    [[nodiscard]] bool tryDrainCopyStream() noexcept;
    void releaseShutdownResources() noexcept;
    void detachPeerLocked(std::string const& peerName) noexcept;
    void reapDetachedPeers() noexcept;
    void reapRetiredEventsLocked() noexcept;
    void recycleEventLocked(CUevent event) noexcept;
    void releaseAllResourcesLocked() noexcept;

    std::string mAgentName;
    int mDeviceId{0};
    CUdevice mCuDevice{0};
    CUcontext mCuContext{nullptr};
    CUstream mCopyStream{nullptr};
    CudaDriverOps const* mOps{nullptr};
    std::int64_t mWorkerShutdownTimeoutMs{5000};

    mutable std::shared_mutex mStateMutex;
    std::atomic<bool> mShutdown{false};
    std::atomic<bool> mStreamDrained{false};
    std::atomic<bool> mHasSubmittedCopies{false};
    std::atomic<std::uint64_t> mSubmitSeq{0};
    std::atomic<std::uint64_t> mDrainedSeq{0};
    std::atomic<std::uint32_t> mActiveStreamSyncs{0};
    std::atomic<bool> mResourcesReleased{false};

    mutable std::mutex mDrainMutex;
    mutable std::mutex mStreamMutex;
    CUevent mShutdownFenceEvent{nullptr};
    bool mShutdownFenceRecorded{false};
    std::vector<CUevent> mAllEvents;
    std::vector<CUevent> mFreeEvents;
    std::vector<CUevent> mPendingReapEvents;

    VramRegionMap mLocalVmmRegions;
    std::unique_ptr<PeerTable> mPeers;

    std::shared_ptr<WorkerContext> mWorkerCtx;
    std::thread mWorkerThread;

    std::atomic<std::uint64_t> mSubmitCount{0};
    std::atomic<std::uint64_t> mFallbackCount{0};
    std::atomic<std::uint64_t> mTotalBytes{0};
};

} // namespace tensorrt_llm::executor::kv_cache
