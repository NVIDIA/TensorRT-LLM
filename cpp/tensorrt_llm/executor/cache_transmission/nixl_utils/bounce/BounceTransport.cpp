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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceTransport.h"

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/BounceNvtx.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/GatherScatterKernel.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/transferAgent.h"

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/common/tllmException.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cuda.h>
#include <limits>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>

namespace tensorrt_llm::executor::kv_cache::bounce
{

char const* toString(BounceFailReason reason)
{
    // Prefixed with the module name: these strings travel up through TransferStatus::
    // getLastStatusStr() into upper-layer error logs, where "RDMA write failed" alone would not
    // say WHICH transport failed.
    switch (reason)
    {
    case BounceFailReason::kNone: return "bounce: none";
    case BounceFailReason::kPlanRejected: return "bounce: plan rejected (request did not fit a transfer plan)";
    case BounceFailReason::kNoProgressTimeout: return "bounce: no GRANT/ACK progress within requestTimeoutMs";
    case BounceFailReason::kPeerDropped: return "bounce: peer dropped (not registered, forgotten or re-registered)";
    case BounceFailReason::kGatherFailed: return "bounce: gather kernel failed (CUDA error)";
    case BounceFailReason::kWriteFailed: return "bounce: RDMA write failed";
    case BounceFailReason::kProtocolError: return "bounce: protocol error (GRANT mispair/plan overflow)";
    case BounceFailReason::kShutdown: return "bounce: transport shut down while pending";
    case BounceFailReason::kPeerNack: return "bounce: receiver reported it cannot complete the chunk/request (NACK)";
    }
    return "bounce: unknown";
}

namespace
{
constexpr char kSep = '\x1f'; // unit separator: agent names won't contain it

// Split large copy runs into pieces of this size when building the batched-copy plan arrays. The
// copy kernel assigns ONE thread block per plan entry, so a plan of a few huge coalesced runs would
// use only a few SMs; splitting restores the grid-level parallelism the pre-coalescing per-desc plan
// had, without giving up the small wire messages.
constexpr std::uint32_t kCopySplitBytes = 64U << 10;

// This entry's split budget: the scratch slots still free after reserving ONE slot for every raw
// entry not yet appended (each needs at least one). Never below 1.
std::size_t splitBudget(std::size_t appended, std::size_t rawRemaining, std::size_t maxEntries)
{
    std::size_t const reserved = appended + rawRemaining;
    return maxEntries > reserved ? maxEntries - reserved : 1;
}

// Number of pieces appendSplitInto() will emit for one raw entry under `maxPieces`: one per full
// kCopySplitBytes piece up to the budget, the remainder as a single (possibly oversized) entry.
// Used for the exact-count pass that lets callers write the plan arrays straight into the pinned
// buffer (the [srcs|dsts|sizes] layout needs the total BEFORE the first write).
std::size_t piecesFor(std::uint32_t size, std::size_t maxPieces)
{
    std::size_t const want = (static_cast<std::size_t>(size) + kCopySplitBytes - 1) / kCopySplitBytes;
    return std::min(std::max<std::size_t>(want, 1), std::max<std::size_t>(maxPieces, 1));
}

// Plan-array views into an exec context's pinned buffer: [srcs(n) | dsts(n) | sizes(n)] — the
// layout launchPrepared() consumes. Callers fill these IN PLACE: one write pass replaces the old
// build-std::vectors-then-memcpy-into-pinned flow (two full passes over the plan arrays per chunk).
struct PlanBufs
{
    std::uint64_t* srcs;
    std::uint64_t* dsts;
    std::uint32_t* sizes;
};

PlanBufs planBufs(ExecCtx* ctx, std::size_t n)
{
    auto* host = static_cast<std::uint8_t*>(ctx->hostPinned);
    std::size_t const b64 = n * sizeof(std::uint64_t);
    return {reinterpret_cast<std::uint64_t*>(host), reinterpret_cast<std::uint64_t*>(host + b64),
        reinterpret_cast<std::uint32_t*>(host + 2 * b64)};
}

// Write (src, dst, size) into the plan buffers at `idx`, split into <= kCopySplitBytes pieces but
// at most `maxPieces` entries (>= 1) — when the budget runs out the remainder goes in as ONE
// oversized entry (the kernel's strided loop handles any size, so an unsplit entry only costs
// parallelism, never correctness). Emits exactly piecesFor(size, maxPieces) entries.
void appendSplitInto(PlanBufs const& bufs, std::size_t& idx, std::uint64_t src, std::uint64_t dst, std::uint32_t size,
    std::size_t maxPieces)
{
    while (size > kCopySplitBytes && maxPieces > 1)
    {
        bufs.srcs[idx] = src;
        bufs.dsts[idx] = dst;
        bufs.sizes[idx] = kCopySplitBytes;
        ++idx;
        src += kCopySplitBytes;
        dst += kCopySplitBytes;
        size -= kCopySplitBytes;
        --maxPieces;
    }
    bufs.srcs[idx] = src;
    bufs.dsts[idx] = dst;
    bufs.sizes[idx] = size;
    ++idx;
}

// Number of plan entries an exec context's scratch can hold. ExecPool allocates 24 bytes per entry
// (two 64-bit addresses + one size_t) so the same pinned buffer serves both cuMemcpyBatchAsync and
// the batched-copy kernel.
std::size_t maxPlanEntries(ExecCtx const* ctx)
{
    return ctx->scratchBytes / (2 * sizeof(std::uint64_t) + sizeof(std::size_t));
}

// Plan-array views into an exec context's pinned buffer for cuMemcpyBatchAsync:
// [CUdeviceptr srcs(n) | CUdeviceptr dsts(n) | size_t sizes(n)].
struct DmaPlanBufs
{
    CUdeviceptr* srcs;
    CUdeviceptr* dsts;
    std::size_t* sizes;
};

DmaPlanBufs dmaPlanBufs(ExecCtx* ctx, std::size_t n)
{
    auto* host = static_cast<std::uint8_t*>(ctx->hostPinned);
    std::size_t const bPtr = n * sizeof(CUdeviceptr);
    return {reinterpret_cast<CUdeviceptr*>(host), reinterpret_cast<CUdeviceptr*>(host + bPtr),
        reinterpret_cast<std::size_t*>(host + 2 * bPtr)};
}

// Launch a batched GPU Copy-Engine DMA transfer using cuMemcpyBatchAsync over plan arrays the
// caller already filled via dmaPlanBufs(). Uses hardware copy engines (zero SMs), avoiding SM
// contention with concurrent model kernels. Returns cudaErrorNotSupported when the driver/device
// lacks cuMemcpyBatchAsync so callers can fall back cleanly to the batched-copy kernel.
cudaError_t launchPreparedDma(ExecCtx* ctx, std::size_t n, cudaStream_t stream)
{
    if (n == 0)
    {
        return cudaSuccess;
    }
#if CUDA_VERSION >= 12080
    static_assert(sizeof(CUdeviceptr) == sizeof(std::uint64_t), "CUdeviceptr must be 64-bit");
    std::size_t const bytesNeeded = n * (2 * sizeof(CUdeviceptr) + sizeof(std::size_t));
    if (bytesNeeded > ctx->scratchBytes)
    {
        return cudaErrorInvalidValue;
    }
    auto const bufs = dmaPlanBufs(ctx, n);

    CUmemcpyAttributes attributes{};
    attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    attributes.flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE;

    // Submit in bounded batches so driver command-buffer limits are respected on large scatter lists.
    constexpr std::size_t kMaxBatch = 16384;
    for (std::size_t off = 0; off < n; off += kMaxBatch)
    {
        std::size_t const batchN = std::min(kMaxBatch, n - off);
        std::size_t firstCopy = 0;
#if CUDA_VERSION >= 13000
        CUresult const cuErr = cuMemcpyBatchAsync(bufs.dsts + off, bufs.srcs + off, bufs.sizes + off, batchN,
            &attributes, &firstCopy, 1, static_cast<CUstream>(stream));
#else
        std::size_t failIdx = 0;
        CUresult const cuErr = cuMemcpyBatchAsync(bufs.dsts + off, bufs.srcs + off, bufs.sizes + off, batchN,
            &attributes, &firstCopy, 1, &failIdx, static_cast<CUstream>(stream));
#endif
        if (cuErr != CUDA_SUCCESS)
        {
            char const* errStr = nullptr;
            (void) cuGetErrorString(cuErr, &errStr);
            TLLM_LOG_WARNING("launchPreparedDma: cuMemcpyBatchAsync failed (batchN=%zu, off=%zu/%zu, cuErr=%d: %s)",
                batchN, off, n, static_cast<int>(cuErr), errStr != nullptr ? errStr : "unknown");
            return cuErr == CUDA_ERROR_NOT_SUPPORTED ? cudaErrorNotSupported : cudaErrorUnknown;
        }
    }
    return cudaSuccess;
#else
    (void) ctx;
    (void) stream;
    return cudaErrorNotSupported;
#endif
}

constexpr auto kMaxAddress = std::numeric_limits<std::uint64_t>::max();

void checkPthread(int result, char const* what)
{
    if (result != 0)
    {
        throw std::system_error(result, std::generic_category(), what);
    }
}

std::uint64_t saturatedEnd(std::uint64_t addr, std::size_t bytes) noexcept
{
    return bytes > kMaxAddress - addr ? kMaxAddress : addr + bytes;
}

// Compute signed byte delta `devAddr - hostAddr` without UB, and apply it back in unsigned math.
std::int64_t computeDevDelta(std::uint64_t devAddr, std::uint64_t hostAddr) noexcept
{
    return static_cast<std::int64_t>(devAddr - hostAddr);
}

std::uint64_t applyDevDelta(std::uint64_t hostAddr, std::int64_t devDelta) noexcept
{
    return hostAddr + static_cast<std::uint64_t>(devDelta);
}

// Query the half-open end address of the single CUDA allocation / cuMemHostRegister chunk
// containing `addr`. Fails closed (returns false) if the driver cannot report a valid non-empty
// range containing `addr`, preventing monolithic slabs that would hide registration boundaries.
bool queryCudaPointerRangeEnd(
    std::uint64_t addr, std::uint64_t& rangeEndOut, CUresult& baseResultOut, CUresult& sizeResultOut) noexcept
{
    CUdeviceptr rangeBase = 0;
    std::size_t rangeSize = 0;
    baseResultOut
        = cuPointerGetAttribute(&rangeBase, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, static_cast<CUdeviceptr>(addr));
    sizeResultOut = cuPointerGetAttribute(&rangeSize, CU_POINTER_ATTRIBUTE_RANGE_SIZE, static_cast<CUdeviceptr>(addr));
    if (baseResultOut != CUDA_SUCCESS || sizeResultOut != CUDA_SUCCESS || rangeSize == 0)
    {
        return false;
    }
    auto const base = static_cast<std::uint64_t>(rangeBase);
    if (addr < base || rangeSize > kMaxAddress - base)
    {
        return false;
    }
    std::uint64_t const rangeEnd = base + rangeSize;
    if (rangeEnd <= addr)
    {
        return false;
    }
    rangeEndOut = rangeEnd;
    return true;
}

// Compute the half-open destination extent end of `run` with strict unsigned overflow checks.
bool computeScatterRunEnd(BounceScatterRun const& run, std::uint64_t& runEndOut) noexcept
{
    if (run.count == 0)
    {
        return false;
    }
    std::uint64_t const steps = static_cast<std::uint64_t>(run.count) - 1ULL;
    if (steps > 0 && run.dstStride > (kMaxAddress - run.dstAddr) / steps)
    {
        return false;
    }
    std::uint64_t const lastDst = run.dstAddr + steps * run.dstStride;
    if (run.pieceSize > kMaxAddress - lastDst)
    {
        return false;
    }
    runEndOut = lastDst + run.pieceSize;
    return true;
}

std::string makeKey(std::string const& peer, std::uint64_t rid)
{
    return peer + kSep + std::to_string(rid);
}

std::pair<std::string, std::uint64_t> splitKey(std::string const& key)
{
    auto pos = key.rfind(kSep);
    return {key.substr(0, pos), std::strtoull(key.c_str() + pos + 1, nullptr, 10)};
}

// Launch the batched copy over plan arrays the CALLER already wrote into the exec context's pinned
// host buffer (via planBufs()/appendSplitInto(): [srcs(n)|dsts(n)|sizes(n)]). Direction-agnostic
// (gather or scatter); the data region (arena offset) is encoded into the srcs/dsts by the caller.
// zeroCopy (default on) skips the H2D of the plan arrays — the kernel reads them straight from
// pinned host via ctx->hostPinnedDev, removing the H2D-then-kernel serialization. Off stages them
// in device scratch first (faster on machines where mapped-host reads are slow).
// Every operation goes to `stream` (ctx->stream, or the receiver's order stream for scatters).
cudaError_t launchPrepared(ExecCtx* ctx, std::size_t n, bool zeroCopy, cudaStream_t stream)
{
    if (n == 0)
    {
        return cudaSuccess;
    }
    std::size_t const b64 = n * sizeof(std::uint64_t);
    std::size_t const b32 = n * sizeof(std::uint32_t);
    // The plan arrays must fit this context's scratch/hostPinned (both sized for maxDescsPerChunk).
    // Callers bound n before writing (planBufs is capacity-unchecked), so this is defense in depth.
    if (2 * b64 + b32 > ctx->scratchBytes)
    {
        return cudaErrorInvalidValue;
    }
    auto* host = static_cast<std::uint8_t*>(ctx->hostPinned);
    // Pick the DEVICE-accessible base for the plan arrays: the pinned buffer's device alias (zeroCopy)
    // or the device scratch we H2D-copy into.
    std::uint8_t* base = nullptr;
    if (zeroCopy && ctx->hostPinnedDev != nullptr)
    {
        base = static_cast<std::uint8_t*>(ctx->hostPinnedDev);
    }
    else
    {
        if (ctx->scratch == nullptr)
        {
            // Unreachable by construction (ExecPool allocates scratch iff !useZeroCopyArguments); log so
            // the returned error is distinguishable from a real launch failure.
            TLLM_LOG_WARNING("launchPrepared: non-zero-copy launch on an exec context without device scratch");
            return cudaErrorInvalidValue;
        }
        base = static_cast<std::uint8_t*>(ctx->scratch);
        cudaError_t const st = cudaMemcpyAsync(base, host, 2 * b64 + b32, cudaMemcpyHostToDevice, stream);
        if (st != cudaSuccess)
        {
            return st;
        }
    }
    auto* dsrcs = reinterpret_cast<std::uint64_t*>(base);
    auto* ddsts = reinterpret_cast<std::uint64_t*>(base + b64);
    auto* dsizes = reinterpret_cast<std::uint32_t*>(base + 2 * b64);
    auto const n32 = static_cast<std::uint32_t>(n); // n <= scratchBytes/24, far below u32 max
    return launchBatchedCopy(dsrcs, ddsts, dsizes, n32, stream);
}

// Copy-engine scatter (scatter_copy_engine): one cudaMemcpy3DBatchAsync per chunk with one 2D copy per coalesced
// run (width = pieceSize, height = count, row lengths = the run's strides; pointer operands count bytes). The copy
// engines use no SMs, so the scatter cannot take an SM that a running forward's persistent grid is waiting for.
// Runs whose strides are shorter than the piece (never produced by the sender's coalescer) go piece by piece.
// Returns the batch-copy error on failure; the caller then re-issues the chunk on the kernel path.
cudaError_t launchCopyEngineScatter(
    std::vector<BounceScatterRun> const& runs, std::uint64_t regionBase, cudaStream_t stream)
{
    thread_local std::vector<cudaMemcpy3DBatchOp> ops;
    ops.clear();
    ops.reserve(runs.size());
    auto push = [&](std::uint64_t src, std::uint64_t dst, std::size_t width, std::size_t height, std::size_t srcPitch,
                    std::size_t dstPitch)
    {
        cudaMemcpy3DBatchOp op{};
        op.src.type = cudaMemcpyOperandTypePointer;
        op.src.op.ptr.ptr = reinterpret_cast<void*>(src);
        op.src.op.ptr.rowLength = srcPitch;
        op.src.op.ptr.layerHeight = 0;
        op.dst.type = cudaMemcpyOperandTypePointer;
        op.dst.op.ptr.ptr = reinterpret_cast<void*>(dst);
        op.dst.op.ptr.rowLength = dstPitch;
        op.dst.op.ptr.layerHeight = 0;
        op.extent = make_cudaExtent(width, height, 1);
        op.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        op.flags = cudaMemcpyFlagPreferOverlapWithCompute;
        ops.push_back(op);
    };
    for (auto const& e : runs)
    {
        if (e.count == 0 || e.pieceSize == 0)
        {
            continue;
        }
        std::uint64_t const src = regionBase + e.bounceOffset;
        if (e.count == 1)
        {
            push(src, e.dstAddr, e.pieceSize, 1, 0, 0);
        }
        else if (e.bounceStride >= e.pieceSize && e.dstStride >= e.pieceSize)
        {
            push(src, e.dstAddr, e.pieceSize, e.count, e.bounceStride, e.dstStride);
        }
        else
        {
            for (std::uint32_t p = 0; p < e.count; ++p)
            {
                push(src + static_cast<std::uint64_t>(p) * e.bounceStride,
                    e.dstAddr + static_cast<std::uint64_t>(p) * e.dstStride, e.pieceSize, 1, 0, 0);
            }
        }
    }
    if (ops.empty())
    {
        return cudaSuccess;
    }
    return cudaMemcpy3DBatchAsync(ops.size(), ops.data(), 0, stream);
}
} // namespace

// ============================================================================
// VerifiedDramRegistry — registered DEVICEMAP DRAM scatter destinations
// ============================================================================

VerifiedDramRegistry::WriterPreferringLock::WriterPreferringLock()
{
    pthread_rwlockattr_t attr;
    checkPthread(pthread_rwlockattr_init(&attr), "pthread_rwlockattr_init");
    int const kindErr = pthread_rwlockattr_setkind_np(&attr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
    int const initErr = (kindErr == 0) ? pthread_rwlock_init(&mLock, &attr) : 0;
    pthread_rwlockattr_destroy(&attr);
    checkPthread(kindErr, "pthread_rwlockattr_setkind_np");
    checkPthread(initErr, "pthread_rwlock_init");
}

VerifiedDramRegistry::WriterPreferringLock::~WriterPreferringLock()
{
    pthread_rwlock_destroy(&mLock);
}

void VerifiedDramRegistry::WriterPreferringLock::lock()
{
    checkPthread(pthread_rwlock_wrlock(&mLock), "pthread_rwlock_wrlock");
}

void VerifiedDramRegistry::WriterPreferringLock::unlock() noexcept
{
    pthread_rwlock_unlock(&mLock);
}

void VerifiedDramRegistry::WriterPreferringLock::lock_shared()
{
    checkPthread(pthread_rwlock_rdlock(&mLock), "pthread_rwlock_rdlock");
}

void VerifiedDramRegistry::WriterPreferringLock::unlock_shared() noexcept
{
    pthread_rwlock_unlock(&mLock);
}

VerifiedDramSlab const* VerifiedDramRegistry::ReadGuard::findCoveringSlab(std::uint64_t addr) const noexcept
{
    auto const& slabs = mRegistry->mSlabs;
    auto const it = std::upper_bound(
        slabs.begin(), slabs.end(), addr, [](std::uint64_t a, VerifiedDramSlab const& s) { return a < s.lo; });
    if (it == slabs.begin())
    {
        return nullptr;
    }
    auto const prev = std::prev(it);
    return (addr >= prev->lo && addr < prev->hi) ? &(*prev) : nullptr;
}

void VerifiedDramRegistry::add(RegisterDescs const& descs, int deviceId)
{
    if (descs.getType() != MemoryType::kDRAM)
    {
        return;
    }
    for (auto const& desc : descs.getDescs())
    {
        addSlab(static_cast<std::uint64_t>(desc.getAddr()), desc.getLen(), deviceId);
    }
}

void VerifiedDramRegistry::addSlab(std::uint64_t addr, std::size_t len, int deviceId)
{
    if (addr == 0 || len == 0 || len > kMaxAddress - addr)
    {
        return;
    }
    TLLM_CUDA_CHECK_WARN(cudaSetDevice(deviceId));
    std::uint64_t const end = addr + len;
    std::vector<VerifiedDramSlab> subSlabs;
    std::uint64_t cur = addr;
    while (cur < end)
    {
        cudaPointerAttributes attr{};
        cudaError_t const attrErr = cudaPointerGetAttributes(&attr, reinterpret_cast<void*>(cur));
        if (attrErr != cudaSuccess)
        {
            (void) cudaGetLastError();
            return;
        }
        if (attr.type != cudaMemoryTypeHost || attr.devicePointer == nullptr)
        {
            return;
        }
        void* devPtr = nullptr;
        if (cudaHostGetDevicePointer(&devPtr, reinterpret_cast<void*>(cur), 0) != cudaSuccess || devPtr == nullptr)
        {
            (void) cudaGetLastError();
            return;
        }
        unsigned int hostFlags = 0;
        if (cudaHostGetFlags(&hostFlags, reinterpret_cast<void*>(cur)) == cudaSuccess)
        {
            if ((hostFlags & cudaHostAllocMapped) == 0)
            {
                return;
            }
        }
        else
        {
            (void) cudaGetLastError();
        }
        std::uint64_t rangeEnd = 0;
        CUresult baseRes = CUDA_SUCCESS;
        CUresult sizeRes = CUDA_SUCCESS;
        if (!queryCudaPointerRangeEnd(cur, rangeEnd, baseRes, sizeRes))
        {
            TLLM_LOG_WARNING(
                "VerifiedDramRegistry: cuPointerGetAttribute range query failed for host addr=0x%llx "
                "(baseRes=%d sizeRes=%d); refusing unsplit slab",
                static_cast<unsigned long long>(cur), static_cast<int>(baseRes), static_cast<int>(sizeRes));
            return;
        }
        std::uint64_t const subEnd = std::min(end, rangeEnd);
        if (subEnd <= cur)
        {
            return;
        }
        subSlabs.push_back(
            VerifiedDramSlab{cur, subEnd, computeDevDelta(reinterpret_cast<std::uint64_t>(devPtr), cur)});
        cur = subEnd;
    }
    if (subSlabs.empty())
    {
        return;
    }
    std::unique_lock<WriterPreferringLock> lk(mLock);
    auto& entry = mRegistrations[Registration{addr, len}];
    entry.count += 1;
    entry.subSlabs = std::move(subSlabs);
    rebuildSlabsLocked();
}

void VerifiedDramRegistry::remove(RegisterDescs const& descs)
{
    if (descs.getType() != MemoryType::kDRAM)
    {
        return;
    }
    std::unique_lock<WriterPreferringLock> lk(mLock);
    bool changed = false;
    for (auto const& desc : descs.getDescs())
    {
        if (desc.getLen() > 0)
        {
            eraseLocked(static_cast<std::uint64_t>(desc.getAddr()), desc.getLen());
            changed = true;
        }
    }
    if (changed)
    {
        rebuildSlabsLocked();
    }
}

void VerifiedDramRegistry::removeSlab(std::uint64_t addr, std::size_t len)
{
    if (len == 0)
    {
        return;
    }
    std::unique_lock<WriterPreferringLock> lk(mLock);
    eraseLocked(addr, len);
    rebuildSlabsLocked();
}

void VerifiedDramRegistry::eraseLocked(std::uint64_t addr, std::size_t len)
{
    if (auto it = mRegistrations.find(Registration{addr, len}); it != mRegistrations.end())
    {
        if (it->second.count > 1)
        {
            it->second.count -= 1;
        }
        else
        {
            mRegistrations.erase(it);
        }
        return;
    }
    std::uint64_t const end = saturatedEnd(addr, len);
    for (auto it = mRegistrations.begin(); it != mRegistrations.end();)
    {
        std::uint64_t const entryEnd = saturatedEnd(it->first.addr, it->first.bytes);
        if (it->first.addr < end && entryEnd > addr)
        {
            it = mRegistrations.erase(it);
        }
        else
        {
            ++it;
        }
    }
}

void VerifiedDramRegistry::rebuildSlabsLocked()
{
    mSlabs.clear();
    for (auto const& [reg, entry] : mRegistrations)
    {
        (void) reg;
        mSlabs.insert(mSlabs.end(), entry.subSlabs.begin(), entry.subSlabs.end());
    }
    std::sort(mSlabs.begin(), mSlabs.end(),
        [](VerifiedDramSlab const& a, VerifiedDramSlab const& b)
        { return std::tie(a.lo, a.hi) < std::tie(b.lo, b.hi); });
    // Compact strictly overlapping sub-slabs (same underlying CUDA host registration chunk) while
    // keeping merely adjacent sub-slabs (s.lo == prev.hi) distinct so cuMemHostRegister boundaries
    // remain visible to scatter boundary splitting.
    std::size_t out = 0;
    for (auto const& s : mSlabs)
    {
        if (out > 0 && s.lo < mSlabs[out - 1].hi)
        {
            if (s.hi > mSlabs[out - 1].hi)
            {
                mSlabs[out - 1].hi = s.hi;
            }
        }
        else
        {
            mSlabs[out++] = s;
        }
    }
    mSlabs.resize(out);
}

VerifiedDramRegistry::ReadGuard VerifiedDramRegistry::read() const
{
    return ReadGuard(*this, std::shared_lock<WriterPreferringLock>(mLock));
}

// ============================================================================
// BounceContext
// ============================================================================

void BounceContext::sendGrants(std::vector<Grant> const& grants)
{
    if (grants.empty())
    {
        return;
    }

    // grants are keyed by flow id ("peer<sep>rid"); split back to (agent name, rid) to address them.
    struct FlowGrant
    {
        RequestToken requestToken;
        std::vector<BounceCreditEntry> credits;
    };

    std::unordered_map<std::string, FlowGrant> byFlow;
    for (auto const& g : grants)
    {
        auto& flowGrant = byFlow.try_emplace(g.flow, FlowGrant{g.requestToken, {}}).first->second;
        // Carry OUR (receiver) device id so the sender writes the remote desc to the right GPU
        // even if the two agents don't share a device index. `regionHandle` (our arena offset) is
        // echoed back in DATA so we can locate + free the region.
        flowGrant.credits.push_back(BounceCreditEntry{g.addr, g.len, static_cast<std::uint32_t>(deviceId), g.offset});
    }
    for (auto const& [flow, flowGrant] : byFlow)
    {
        auto [peer, rid] = splitKey(flow);
        sendReply(peer, encodeGrant(rid, flowGrant.requestToken, flowGrant.credits));
    }
}

void BounceContext::warnUnauthorized(BounceMsgType type, char const* reason)
{
    auto const dropped = mUnauthorizedMessages.fetch_add(1, std::memory_order_relaxed) + 1;
    if ((dropped & (dropped - 1)) == 0)
    {
        TLLM_LOG_WARNING("BounceTransport(%s): dropped a control message of type %u: %s (%llu dropped so far)",
            selfName.c_str(), static_cast<unsigned>(type), reason, static_cast<unsigned long long>(dropped));
    }
}

bool BounceContext::registerPeer(std::string const& peer, std::string const& endpoint, ReceiveToken const& receiveToken)
{
    std::unique_lock<std::shared_mutex> lk(mPeerMu);
    mPeerReceiveTokens.erase(peer);
    mChannel->removePeer(peer);
    if (!mChannel->addPeer(peer, endpoint))
    {
        return false;
    }
    mPeerReceiveTokens.insert_or_assign(peer, receiveToken);
    return true;
}

void BounceContext::unregisterPeer(std::string const& peer)
{
    std::unique_lock<std::shared_mutex> lk(mPeerMu);
    mPeerReceiveTokens.erase(peer);
    mChannel->removePeer(peer);
}

bool BounceContext::addReplyRoute(std::string const& peer, std::string const& endpoint)
{
    std::unique_lock<std::shared_mutex> lk(mPeerMu);
    return mChannel->addPeer(peer, endpoint); // idempotent: an existing route is kept
}

std::optional<ReceiveToken> BounceContext::registeredReceiveToken(std::string const& peer) const
{
    std::shared_lock<std::shared_mutex> lk(mPeerMu);
    auto const it = mPeerReceiveTokens.find(peer);
    if (it == mPeerReceiveTokens.end())
    {
        return std::nullopt;
    }
    return it->second;
}

bool BounceContext::sendToRegisteredPeer(
    std::string const& peer, ReceiveToken const& receiveToken, std::string const& blob)
{
    std::shared_lock<std::shared_mutex> lk(mPeerMu);
    auto const it = mPeerReceiveTokens.find(peer);
    if (it == mPeerReceiveTokens.end() || it->second != receiveToken)
    {
        return false;
    }
    mChannel->sendTo(peer, blob);
    return true;
}

// ============================================================================
// BounceReceiver — [R] role
// ============================================================================

BounceReceiver::BounceReceiver(BounceContext& ctx)
    : mCtx(ctx)
{
}

void BounceReceiver::startWorkers()
{
    std::uint32_t const workers = mCtx.cfg.scatterWorkerCount > 0 ? mCtx.cfg.scatterWorkerCount : 1;
    mWorkers.reserve(workers);
    for (std::uint32_t i = 0; i < workers; ++i)
    {
        mWorkers.emplace_back(&BounceReceiver::scatterWorkerLoop, this);
    }
}

void BounceReceiver::wake()
{
    // Take mJobMu so the notify is ordered against a worker's predicate check. The wait predicate
    // reads mCtx.stop, which shutdown() sets WITHOUT holding mJobMu — a naked notify_all can then
    // fire in the window between a worker evaluating the predicate false and parking, and is lost
    // forever (no later notifier exists once the IO thread is joined), hanging joinWorkers().
    std::lock_guard<std::mutex> lk(mJobMu);
    mJobCv.notify_all();
}

void BounceReceiver::joinWorkers()
{
    for (auto& t : mWorkers)
    {
        if (t.joinable())
        {
            t.join();
        }
    }
    // Workers are gone; any never-dequeued job still holds an open queue-wait span — close them so
    // shutdown doesn't leave dangling NVTX ranges (their regions die with the arena right after).
    std::lock_guard<std::mutex> lk(mJobMu);
    for (auto& j : mJobs)
    {
        bounceRangeEnd(j.nvtxQueue);
    }
}

void BounceReceiver::onWant(std::string const& peer, BounceMsgHeader const& h, std::string const& blob)
{
    std::vector<std::uint32_t> chunkBytes;
    std::string endpoint;
    if (!decodeWant(blob, h, chunkBytes, endpoint))
    {
        return;
    }
    auto const key = makeKey(peer, h.requestId);
    if (isCancelWant(chunkBytes))
    {
        onCancel(peer, h, key, endpoint);
        return;
    }
    // Self-bootstrap the reverse control path. Disaggregated serving supports one-directional
    // metadata exchange: the KV sender may load our agent metadata without us loading the sender's.
    // In that case we have no reverse route for GRANT/ACK, so add one to the sender endpoint carried
    // by WANT here. It never replaces an existing route and never carries `peer`'s receive token
    // (BounceContext::addReplyRoute).
    if (!bootstrapReplyRoute(peer, endpoint))
    {
        return;
    }
    // A non-empty WANT has no retransmission path (submit() sends it exactly once per fresh rid),
    // so one for an already-tracked flow is a replay or rid collision. Re-queueing would re-grant
    // over the still-held regions — the sender never writes the extras, so they leak — and the
    // lease refresh inside onWant would keep the flow forever off staleFlows(), defeating the
    // reclaim path that exists for exactly this state. Drop it, mirroring the duplicate-DATA and
    // stale-ACK handling. (Check-then-act is safe: all flow-state mutation happens on this IO
    // thread; app threads only acquireLocal().) Checked BEFORE the chunk-size gate so a replay of
    // a live request can never be NACKed. Its request token is not checked: a duplicate is dropped
    // whatever token it carries, so only a cancel needs the flow's token.
    if (mCtx.scheduler.knowsFlow(key))
    {
        TLLM_LOG_WARNING("BounceTransport(%s): dropped duplicate WANT from peer %s rid=%llu", mCtx.selfName.c_str(),
            peer.c_str(), static_cast<unsigned long long>(h.requestId));
        return;
    }
    // Range check on input from any holder of this agent's receive token, which dispatch() already
    // verified: a buggy or mis-configured peer, or one acting in bad faith. The handshake pins both
    // sides to the same effective maxChunkSizeBytes (already clamped to usable arena capacity in the
    // ctor), so a compliant sender never emits a chunk of 0 or above that cap. An ungrantable size must not
    // reach the scheduler: BuddyAllocator::alloc() can never satisfy it, the flow would stay
    // blocked forever, and once maybeActivateDrain() latches it as the drain flow every grant to
    // every peer stops — with no reclaim path, because a pending-only flow holds no regions and
    // the lease sweep skips it.
    for (auto const bytes : chunkBytes)
    {
        if (bytes == 0 || bytes > mCtx.cfg.maxChunkSizeBytes)
        {
            TLLM_LOG_WARNING("BounceTransport(%s): rejected WANT from peer %s rid=%llu: chunk size %u outside (0, %zu]",
                mCtx.selfName.c_str(), peer.c_str(), static_cast<unsigned long long>(h.requestId), bytes,
                static_cast<std::size_t>(mCtx.cfg.maxChunkSizeBytes));
            // Request-level NACK: the sender fails now instead of waiting out requestTimeoutMs.
            mCtx.sendReply(peer, encodeNack(h.requestId, h.requestToken, 0, 0));
            return;
        }
    }
    mCtx.sendGrants(mCtx.scheduler.onWant(key, chunkBytes, h.requestToken));
}

void BounceReceiver::onCancel(
    std::string const& peer, BounceMsgHeader const& h, std::string const& key, std::string const& endpoint)
{
    // The token check precedes the route bootstrap: a refused cancel installs no route.
    if (!carriesFlowToken(key, h))
    {
        return;
    }
    // Reclaim even without a reply route, so flow state left by an earlier, valid WANT is freed.
    bool const canReply = bootstrapReplyRoute(peer, endpoint);
    // Explicit cancel/abort (the sender failed or retracted): precisely free this flow's
    // granted-but-unwritten regions now — otherwise they stay held until peer loss and a
    // long-running receiver leaks up to one request's in-flight allocation cap per failed rid.
    // Any region whose scatter is still running is deferred (flagged orphaned in mScattering,
    // freed on completion).
    // Immediate free (no quarantine) is safe HERE because a cancel is sender-initiated: the
    // sender defers it until its last in-flight RDMA write reached a terminal state
    // (mPendingCancel / drainOrphanLocal), so nothing can still be writing these regions.
    reclaimAndFlagDeferred(
        [&](auto const& busy, auto& deferred) { return mCtx.scheduler.reclaimFlow(key, busy, deferred); });
    if (canReply)
    {
        mDrainAcks.emplace(key, DrainAck{peer, h.requestId, h.requestToken});
        acknowledgeDrained(key);
    }
}

bool BounceReceiver::carriesFlowToken(std::string const& key, BounceMsgHeader const& h)
{
    auto const recorded = mCtx.scheduler.requestToken(key);
    if (!recorded || *recorded == h.requestToken)
    {
        return true;
    }
    mCtx.warnUnauthorized(static_cast<BounceMsgType>(h.msgType), "the request token is not its flow's");
    return false;
}

bool BounceReceiver::bootstrapReplyRoute(std::string const& peer, std::string const& endpoint)
{
    try
    {
        return mCtx.addReplyRoute(peer, endpoint);
    }
    catch (tensorrt_llm::common::TllmException const& e)
    {
        // A malformed WANT is peer input on the reactor thread. Reject it without allowing an
        // exception to escape the thread (registerPeerHandshake applies the same posture for the
        // out-of-band endpoint: catch, warn, fall back to NIXL).
        TLLM_LOG_WARNING(
            "BounceTransport(%s): rejected WANT from peer %s: %s", mCtx.selfName.c_str(), peer.c_str(), e.what());
        return false;
    }
}

void BounceReceiver::onData(std::string const& peer, BounceMsgHeader const& h, std::string const& blob)
{
    // Covers DATA decode + scatter-job enqueue on the receiver IO thread — the receiver-side
    // software leg of the sender's ackWait (the message copy cost scales with the entry count).
    BounceNvtxScope onDataScope(kNvtxOnData, "onData rid=%llu chunk=%u bytes=%zu",
        static_cast<unsigned long long>(h.requestId), h.chunkIdx, blob.size());
    std::vector<BounceScatterRun> entries;
    if (!decodeScatter(blob, h, entries))
    {
        return;
    }
    auto const key = makeKey(peer, h.requestId);
    // Only the flow's sender knows its request token: a DATA without it was not sent for this flow.
    if (!carriesFlowToken(key, h))
    {
        return;
    }
    // Drop a DATA whose region this flow no longer holds — it was cancelled/reclaimed (e.g. an empty
    // WANT raced ahead of this DATA), and the region may have been re-granted to another flow.
    // Scattering it would read a freed/re-owned region and corrupt that other flow's data.
    if (!mCtx.scheduler.heldByFlow(key, h.regionHandle))
    {
        return;
    }
    ScatterJob job;
    job.key = key;
    job.peer = peer;
    job.rid = h.requestId;
    job.chunkIdx = h.chunkIdx;
    job.requestToken = h.requestToken;
    job.offset = h.regionHandle;
    // Capture the granted region's byte size HERE (IO thread) — the scatter worker cannot query the
    // IO-thread-only scheduler. Used to bound scatter reads to THIS flow's region (below).
    job.regionBytes = mCtx.scheduler.regionBytes(h.regionHandle);
    job.entries = std::move(entries);
    job.nvtxQueue = bounceRangeStart(
        kNvtxScatterQueue, "scatterQueue rid=%llu chunk=%u", static_cast<unsigned long long>(h.requestId), h.chunkIdx);
    // DATA is not retransmitted by this protocol. An occupied region therefore indicates stale or
    // malformed input; drop it instead of adding replay state or risking two readers of one grant.
    if (!mScattering.emplace(job.offset, ActiveScatter{key}).second)
    {
        TLLM_LOG_WARNING("BounceTransport(%s): dropping duplicate DATA peer=%s rid=%llu chunk=%u region=%llu",
            mCtx.selfName.c_str(), peer.c_str(), static_cast<unsigned long long>(h.requestId), h.chunkIdx,
            static_cast<unsigned long long>(h.regionHandle));
        bounceRangeEnd(job.nvtxQueue);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mJobMu);
        mJobs.emplace_back(std::move(job));
    }
    mJobCv.notify_one();
}

std::unordered_set<std::uint64_t> BounceReceiver::scatteringRegions() const
{
    std::unordered_set<std::uint64_t> busy;
    busy.reserve(mScattering.size());
    for (auto const& [off, scatter] : mScattering)
    {
        busy.insert(off);
    }
    return busy;
}

void BounceReceiver::reclaimAndFlagDeferred(
    std::function<std::vector<Grant>(std::unordered_set<std::uint64_t> const&, std::vector<std::uint64_t>&)> const&
        reclaim)
{
    std::vector<std::uint64_t> deferred;
    mCtx.sendGrants(reclaim(scatteringRegions(), deferred));
    for (auto off : deferred)
    {
        mScattering.at(off).orphaned = true;
    }
}

bool BounceReceiver::drainScatterDone()
{
    std::deque<ScatterDone> done;
    {
        std::lock_guard<std::mutex> lk(mDoneMu);
        done.swap(mDone);
    }
    if (done.empty())
    {
        return false;
    }
    // Bookkeeping only (the ACK itself was sent by the worker): region frees + re-grants.
    BounceNvtxScope drainScope(kNvtxDoneDrain, "doneDrain n=%zu", done.size());
    for (auto& d : done)
    {
        // The ACK was already sent by the scatter worker itself (latency: it is on the sender's
        // ackWait critical path); only the region bookkeeping happens here, on the IO thread.
        // Worker finished reading this region. Was its flow reclaimed (peer gone / cancel) mid-scatter?
        auto it = mScattering.find(d.offset);
        bool const orphaned = (it != mScattering.end()) && it->second.orphaned;
        if (it != mScattering.end())
        {
            mScattering.erase(it);
        }
        if (orphaned)
        {
            // Flow was reclaimed while this scatter ran; the region was kept out of the arena so it
            // couldn't be re-granted under the worker. Now it's safe to free.
            mCtx.sendGrants(mCtx.scheduler.freeOrphanRegion(d.offset));
        }
        else
        {
            mCtx.sendGrants(mCtx.scheduler.onScatterDone(d.key, d.offset));
        }
        mScatterDrainUnproven |= !d.destinationDrained;
        acknowledgeDrained(d.key);
    }
    return true;
}

void BounceReceiver::acknowledgeDrained(std::string const& key)
{
    auto const [first, last] = mDrainAcks.equal_range(key);
    if (first == last
        || std::any_of(
            mScattering.begin(), mScattering.end(), [&](auto const& entry) { return entry.second.key == key; }))
    {
        return;
    }
    if (!mScatterDrainUnproven)
    {
        for (auto it = first; it != last; ++it)
        {
            mCtx.sendReply(it->second.peer, encodeDrainAck(it->second.rid, it->second.requestToken));
        }
    }
    mDrainAcks.erase(first, last);
}

void BounceReceiver::forget(std::string const& peer)
{
    // Reclaim every flow this peer was granted ("peer\x1f rid").
    // (1) Drop this peer's not-yet-started scatter jobs — no point scattering for a gone peer; their
    //     incoming regions are quarantined (or freed) by the reclaim below. A queued job whose
    //     flow was ALREADY reclaimed (cancel / lease expiry flagged it orphaned in mScattering) sits
    //     in the scheduler's orphan set; collect those offsets here and free them in (4), AFTER the
    //     peer's flows are dropped — freeOrphanRegion runs schedule(), which would otherwise grant the
    //     freed region straight back to a flow of the very peer being forgotten.
    std::vector<std::uint64_t> orphanedOffsets;
    {
        std::lock_guard<std::mutex> lk(mJobMu);
        std::deque<ScatterJob> keep;
        for (auto& j : mJobs)
        {
            if (j.peer == peer)
            {
                bounceRangeEnd(j.nvtxQueue); // job dropped, close its queue-wait span
                auto it = mScattering.find(j.offset);
                if (it != mScattering.end())
                {
                    if (it->second.orphaned)
                    {
                        orphanedOffsets.push_back(j.offset);
                    }
                    mScattering.erase(it);
                }
            }
            else
            {
                keep.push_back(std::move(j));
            }
        }
        mJobs.swap(keep);
    }
    // (2) Regions of this peer still scattering are reads already RUNNING in a worker — they must not
    //     be re-granted until the worker finishes. reclaimByPrefix defers those; we flag them orphaned
    //     in mScattering so drainScatterDone frees them via freeOrphanRegion on completion.
    // (3) Every OTHER held region may STILL be RDMA-written by the peer: forget() is
    //     receiver-initiated (invalidateRemoteAgent), so — unlike an explicit cancel — no
    //     sender-side drain guarantees those writes ended, and a one-sided write cannot be aborted.
    //     quarantineFor > 0 keeps them out of the arena until checkTimeouts()'s reapQuarantine.
    reclaimAndFlagDeferred(
        [&](auto const& busy, auto& deferred)
        {
            return mCtx.scheduler.reclaimByPrefix(
                peer + kSep, busy, deferred, std::chrono::milliseconds(std::max(0, mCtx.cfg.quarantineMs)));
        });
    // (4) Now that none of this peer's flows is in the ring, free the orphaned regions collected in
    //     (1); the re-grants can only reach other peers.
    for (auto const off : orphanedOffsets)
    {
        mCtx.sendGrants(mCtx.scheduler.freeOrphanRegion(off)); // mirrors drainScatterDone
    }
    std::erase_if(mDrainAcks, [&](auto const& entry) { return entry.second.peer == peer; });
}

void BounceReceiver::checkTimeouts()
{
    auto const now = std::chrono::steady_clock::now();
    if (now < mNextSweep)
    {
        return; // throttled: no need to scan on every ~1ms tick
    }
    // Drain time-box is otherwise only re-evaluated on scheduler events; a quiet system needs this
    // regardless of whether the lease/quarantine sweeps below are enabled.
    mCtx.sendGrants(mCtx.scheduler.pollDrain());
    // Sweep granularity follows the smallest ENABLED timeout (a tenth of it, clamped to
    // [50ms, 1s]) instead of a fixed constant: the 60s/30s defaults yield a 1s sweep, while a
    // config that shrinks the timeouts to sub-second (tests, debugging) automatically gets a
    // proportionally finer sweep — no hidden floor under the configured values.
    int smallestMs = mCtx.cfg.receiverFlowTimeoutMs > 0 ? mCtx.cfg.receiverFlowTimeoutMs : 0;
    if (mCtx.cfg.quarantineMs > 0)
    {
        smallestMs = smallestMs > 0 ? std::min(smallestMs, mCtx.cfg.quarantineMs) : mCtx.cfg.quarantineMs;
    }
    if (smallestMs <= 0)
    {
        // Lease disabled AND quarantine disabled: nothing is ever quarantined (reclaims free
        // immediately) and no flow can go stale — nothing to sweep for.
        mNextSweep = now + std::chrono::seconds(1);
        return;
    }
    mNextSweep = now
        + std::clamp(
            std::chrono::milliseconds(smallestMs / 10), std::chrono::milliseconds(50), std::chrono::milliseconds(1000));
    // Quarantine over for any expired region: no write posted before its flow's lease expired can
    // plausibly still be in flight, so it may re-enter circulation (and may grant a waiter).
    mCtx.sendGrants(mCtx.scheduler.reapQuarantine());
    if (mCtx.cfg.receiverFlowTimeoutMs <= 0)
    {
        // Defensive only, mirroring BounceSender::checkTimeouts(): the config layer rejects
        // request_timeout_ms <= 0 and the lease is derived from it, so this is reachable only
        // through a directly-constructed BounceConfig.
        return;
    }
    for (auto const& flow : mCtx.scheduler.staleFlows(std::chrono::milliseconds(mCtx.cfg.receiverFlowTimeoutMs)))
    {
        // The flow's sender went silent after taking grants: it is dead or unreachable (a LIVE
        // sender either makes progress or abandons via requestTimeoutMs + cancel well before this
        // lease expires). Reclaim the whole flow — regions a worker still reads defer as orphans,
        // all others quarantine (the silent peer's NIC may still be writing them).
        auto const [peer, rid] = splitKey(flow);
        TLLM_LOG_WARNING(
            "BounceTransport(%s): flow lease expired (no progress within %d ms) peer=%s rid=%llu -> reclaiming "
            "(regions quarantined for %d ms before reuse)",
            mCtx.selfName.c_str(), mCtx.cfg.receiverFlowTimeoutMs, peer.c_str(), static_cast<unsigned long long>(rid),
            mCtx.cfg.quarantineMs);
        reclaimAndFlagDeferred(
            [&](auto const& busy, auto& deferred)
            {
                return mCtx.scheduler.reclaimFlow(
                    flow, busy, deferred, std::chrono::milliseconds(std::max(0, mCtx.cfg.quarantineMs)));
            });
    }
}

bool BounceReceiver::setOrderStream(cudaStream_t stream)
{
    if (!mCtx.cfg.scatterOnOrderStream)
    {
        TLLM_LOG_INFO("BounceTransport(%s): scatter_on_order_stream is off -> scatters stay on private copy streams",
            mCtx.selfName.c_str());
        return false;
    }
    if (stream != nullptr)
    {
        int dev = -1;
        cudaError_t const err = cudaStreamGetDevice(stream, &dev);
        if (err != cudaSuccess)
        {
            (void) cudaGetLastError();
            TLLM_LOG_WARNING("BounceTransport(%s): cannot query the order stream's device (%s) -> not set",
                mCtx.selfName.c_str(), cudaGetErrorString(err));
            return false;
        }
        if (dev != mCtx.deviceId)
        {
            TLLM_LOG_WARNING("BounceTransport(%s): order stream is on device %d, transport on device %d -> not set",
                mCtx.selfName.c_str(), dev, mCtx.deviceId);
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lk(mOrderMu);
        mOrderStream = stream;
    }
    TLLM_LOG_INFO("BounceTransport(%s): receive scatters %s", mCtx.selfName.c_str(),
        stream != nullptr ? "ordered on the registered stream" : "on private copy streams");
    return true;
}

cudaError_t BounceReceiver::launchScatter(
    ExecCtx* ctx, std::size_t n, cudaStream_t& launchStream, bool& eventRecorded, bool* orderUnavailable)
{
    eventRecorded = false;
    launchStream = ctx->stream;
    std::unique_lock<std::mutex> lk(mOrderMu, std::defer_lock);
    cudaStream_t order = nullptr;
    if (mCtx.cfg.scatterOnOrderStream)
    {
        lk.lock();
        order = mOrderStream;
        if (order != nullptr)
        {
            // A copy enqueued on a capturing stream would become part of the captured graph (and be
            // replayed later with stale plan arrays): keep it on the private stream instead.
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            cudaError_t const capErr = cudaStreamIsCapturing(order, &capture);
            if (capErr != cudaSuccess || capture != cudaStreamCaptureStatusNone)
            {
                (void) cudaGetLastError();
                if (!mWarnedCaptureFallback.exchange(true))
                {
                    TLLM_LOG_WARNING(
                        "BounceTransport(%s): order stream is capturing (or not queryable: %s) -> this scatter "
                        "runs on a private copy stream (warned once)",
                        mCtx.selfName.c_str(), cudaGetErrorString(capErr));
                }
                order = nullptr;
            }
        }
        if (order == nullptr)
        {
            lk.unlock();
        }
    }
    if (order == nullptr)
    {
        if (orderUnavailable != nullptr)
        {
            // The caller covers this scatter with the copy engines instead of a kernel on ctx->stream.
            *orderUnavailable = true;
            return cudaErrorNotReady;
        }
        return launchPrepared(ctx, n, mCtx.cfg.useZeroCopyArguments, ctx->stream);
    }
    launchStream = order;
    cudaError_t err = launchPrepared(ctx, n, mCtx.cfg.useZeroCopyArguments, order);
    if (err == cudaSuccess)
    {
        // Completion is tracked with this context's own event, never by synchronizing the order
        // stream: that would also wait for work enqueued there after the scatter.
        err = cudaEventRecord(ctx->event, order);
        eventRecorded = err == cudaSuccess;
    }
    lk.unlock();
    if (err != cudaSuccess)
    {
        // Part of the plan (the H2D of the plan arrays, or the kernel) may already be queued and still
        // reads the region / pinned plan buffers: drain before the caller releases them.
        (void) cudaGetLastError();
        (void) cudaStreamSynchronize(order);
        (void) cudaGetLastError();
        return err;
    }
    mOrderedScatters.fetch_add(1, std::memory_order_relaxed);
    return cudaSuccess;
}

cudaError_t BounceReceiver::waitScatter(ExecCtx* ctx, cudaStream_t launchStream, bool eventRecorded)
{
    return eventRecorded ? cudaEventSynchronize(ctx->event) : cudaStreamSynchronize(launchStream);
}

void BounceReceiver::recoverScatterJob(ScatterJob const& job, ExecCtx* ctx, cudaStream_t launchStream,
    bool eventRecorded, bool acked, bool nackSent, bool donePushed, bool destinationDrained, char const* what)
{
    TLLM_LOG_WARNING(
        "BounceTransport(%s): scatter worker exception rid=%llu chunk=%u: %s (acked=%d nackSent=%d "
        "donePushed=%d)",
        mCtx.selfName.c_str(), static_cast<unsigned long long>(job.rid), job.chunkIdx, what, static_cast<int>(acked),
        static_cast<int>(nackSent), static_cast<int>(donePushed));
    if (ctx != nullptr)
    {
        // A scatter kernel may still be reading the region: drain the stream before the ScatterDone
        // below lets the scheduler re-grant it. Best effort — the error (if any) is already logged.
        destinationDrained = waitScatter(ctx, launchStream, eventRecorded) == cudaSuccess;
        (void) cudaGetLastError();
        mCtx.exec->release(ctx);
    }
    // An ACK that was attempted (delivered or not) must never be followed by a NACK: a duplicated or
    // lost ACK is harmless (the sender times out), an ACK+NACK pair is contradictory. Likewise a NACK
    // already attempted is not repeated.
    if (!acked && !nackSent)
    {
        try
        {
            mCtx.sendReply(job.peer, encodeNack(job.rid, job.requestToken, job.chunkIdx, job.offset));
        }
        catch (std::exception const& sendErr)
        {
            TLLM_LOG_WARNING("BounceTransport(%s): NACK send failed rid=%llu chunk=%u: %s", mCtx.selfName.c_str(),
                static_cast<unsigned long long>(job.rid), job.chunkIdx, sendErr.what());
        }
    }
    if (!donePushed) // donePushed is set only after a successful push, so this never duplicates it
    {
        std::lock_guard<std::mutex> lk(mDoneMu);
        mDone.push_back(ScatterDone{job.key, job.offset, destinationDrained});
    }
}

void BounceReceiver::scatterWorkerLoop()
{
    bounceNameThread("bounceScatter");
    // Pin this worker to our device. Can't throw out of a thread fn -> warn-only (the loop's CUDA ops
    // would then target the wrong device, so this is a real fault, just non-recoverable here).
    TLLM_CUDA_CHECK_WARN(cudaSetDevice(mCtx.deviceId));
    while (true)
    {
        ScatterJob job;
        {
            std::unique_lock<std::mutex> lk(mJobMu);
            mJobCv.wait(lk, [this] { return !mJobs.empty() || mCtx.stop.load(std::memory_order_acquire); });
            if (mJobs.empty())
            {
                if (mCtx.stop.load(std::memory_order_acquire))
                {
                    break;
                }
                continue;
            }
            job = std::move(mJobs.front());
            mJobs.pop_front();
        }
        // Declared outside the try so the handler can return a still-held context and knows which
        // completion steps already happened (no duplicate NACK after an ACK, no duplicate ScatterDone).
        ExecCtx* ctx = nullptr;
        cudaStream_t launchStream = nullptr; // stream the scatter was enqueued on; ctx->stream once acquired
        bool eventRecorded = false;          // ctx->event marks the scatter's completion on the order stream
        bool acked = false;      // set BEFORE the ACK send: an attempted ACK must never be followed by a NACK
        bool nackSent = false;   // set BEFORE the NACK send: never NACK twice
        bool donePushed = false; // set AFTER the push: the handler pushes iff the push did not happen
        bool destinationDrained = true;
        // Taken once the job has an exec context and held until this iteration ends: after the stream
        // completed and the reply is queued, on the exception path too (recoverScatterJob synchronizes
        // the stream first). See NixlTransferAgent::lockRegisteredVram and VerifiedDramRegistry.
        std::optional<RegisteredVram::ReadGuard> vram;
        std::optional<VerifiedDramRegistry::ReadGuard> dram;
        // A throw out of a worker thread would std::terminate the process; on any exception the
        // handler below releases the context, NACKs the chunk and still queues the ScatterDone so
        // the region is never leaked.
        try
        {
            bounceRangeEnd(job.nvtxQueue); // dequeued: the queue-wait leg ends here
            // Covers exec-context acquire + scatter launch + stream sync (the scatter's real GPU wait).
            BounceNvtxScope scatterScope(kNvtxScatter, "scatter rid=%llu chunk=%u n=%zu",
                static_cast<unsigned long long>(job.rid), job.chunkIdx, job.entries.size());
            // Borrow an exec context (stream/scratch) for this scatter. The arena region (job.offset) is
            // held by the scheduler until ACK; the exec context is needed only while the copy runs, so
            // it comes from the small shared pool. If all are busy, briefly retry (backpressure, never
            // deadlock — senders release contexts independently of local scatter progress).
            while ((ctx = mCtx.exec->tryAcquire()) == nullptr)
            {
                if (mCtx.stop.load(std::memory_order_acquire))
                {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            if (ctx == nullptr)
            {
                break; // shutting down
            }
            // Private stream until a launch moves the scatter to the order stream.
            launchStream = ctx->stream;
            auto const n = static_cast<std::uint32_t>(job.entries.size());
            vram.emplace(mCtx.agent.lockRegisteredVram());
            dram.emplace(mDramRegistry->read());
            // Validate every scatter SOURCE stays inside THIS flow's granted region before launching.
            // bounceOffset/size come from the peer's DATA message; a buggy/hostile peer (or a reordered
            // GRANT) could point them past the region and, if we only bounded against the whole arena,
            // read from an ADJACENT flow's region and copy its bytes into our KV — silent cross-flow
            // corruption. The region is one buddy block [regionBase, regionBase+regionBytes) owned solely
            // by this flow, so bounding to it prevents any cross-flow read. Every DESTINATION must lie in
            // VRAM or DEVICEMAP DRAM this agent registered through registerMemory, the memory a standard
            // NIXL peer can already write. Any bad entry -> skip launch, NACK, no ACK.
            // regionBytes==0 means the region wasn't allocated (stale) -> reject the whole job.
            std::uint64_t const arenaLo = mCtx.arena->baseAddr();
            auto const regionBase = arenaLo + job.offset;
            bool srcInBounds = (job.regionBytes > 0 && regionBase + job.regionBytes <= arenaLo + mCtx.arena->bytes());
            // Scatter into the final dst, then wait so the data is at dst before we ACK. A bad source, a
            // failed launch, OR a stream error must NOT produce an ACK — an ACK tells the sender its KV
            // data landed, so a false ACK here is silent corruption. On error the worker sends a NACK
            // instead (the sender fails immediately with kPeerNack) and the done queue still releases
            // the region.
            cudaError_t launchErr = cudaErrorInvalidValue;
            bool dstInBounds = false; // checked only for a job that passed the source and piece checks
            bool admitted = false;    // the source, piece-cap and destination checks all passed
            {
                // Prep leg: bounds-check + plan-array build + DMA/kernel launch (host-side cost).
                BounceNvtxScope prepScope(kNvtxScatterPrep, "scatterPrep rid=%llu chunk=%u n=%u",
                    static_cast<unsigned long long>(job.rid), job.chunkIdx, n);
                // Entries arrive as COALESCED runs (contiguous or strided; see BounceScatterRun).
                // Piece counts come from the peer's DATA message — a peer built with a larger
                // maxChunkSizeBytes can carry more pieces than our pinned/scratch hold; reject rather
                // than overflow (no launch -> NACK, the sender fails immediately; never a false ACK).
                std::size_t const maxEntries = maxPlanEntries(ctx);
                std::uint64_t rawPieces = 0;
                for (std::uint32_t i = 0; i < n; ++i)
                {
                    auto const& e = job.entries[i];
                    // Run-level source bounds: every piece p reads region[bounceOffset + p*bounceStride
                    // .. +pieceSize). count-1 and bounceStride are both u32 so the span product cannot
                    // overflow u64. A count of 0 is malformed (a run always carries >= 1 piece).
                    std::uint64_t const span = static_cast<std::uint64_t>(e.count - 1) * e.bounceStride + e.pieceSize;
                    srcInBounds = srcInBounds && e.count >= 1 && e.bounceOffset <= job.regionBytes
                        && span <= job.regionBytes - e.bounceOffset;
                    rawPieces += std::max<std::uint32_t>(e.count, 1);
                }
                // Reject an oversized run list BEFORE destination verification: per-piece checks iterate
                // once per piece, so a hostile/corrupt DATA (per-run count near 2^32 passes the span
                // check when bounceStride is 0) could otherwise pin this worker — and its region —
                // for days.
                if (srcInBounds && rawPieces > maxEntries)
                {
                    TLLM_LOG_WARNING(
                        "BounceTransport(%s): rejected scatter with %llu pieces (max %zu) rid=%llu chunk=%u",
                        mCtx.selfName.c_str(), static_cast<unsigned long long>(rawPieces), maxEntries,
                        static_cast<unsigned long long>(job.rid), job.chunkIdx);
                    srcInBounds = false;
                }

                // A registered order stream keeps the kernel scatter between forwards (no SM sharing, and it
                // is faster than the copy engines on small pieces); the copy engines cover every receiver
                // without one, so no scatter ever needs an SM a persistent forward grid is holding.
                bool orderRegistered = false;
                if (mCtx.cfg.scatterOnOrderStream)
                {
                    std::lock_guard<std::mutex> olk(mOrderMu);
                    orderRegistered = mOrderStream != nullptr;
                }

                auto const deviceId = static_cast<std::uint32_t>(mCtx.deviceId);
                bool allVram = false;
                if (srcInBounds)
                {
                    allVram = std::all_of(job.entries.begin(), job.entries.end(),
                        [&](BounceScatterRun const& run) { return vram->covers(run, deviceId); });
                }

                if (srcInBounds && allVram)
                {
                    dstInBounds = true;
                    admitted = true;
                    bool copyEngineDone = false;
                    bool dmaDone = false;

                    // Scatter the job with cudaMemcpy3DBatchAsync on ctx->stream; false (nothing left
                    // reading the region) when it fails, and the kernel path re-issues the chunk.
                    auto const tryCopyEngine = [&]() -> bool
                    {
                        cudaError_t const ceErr = launchCopyEngineScatter(job.entries, regionBase, ctx->stream);
                        if (ceErr == cudaSuccess)
                        {
                            launchErr = cudaSuccess;
                            launchStream = ctx->stream;
                            eventRecorded = false;
                            mCopyEngineScatters.fetch_add(1, std::memory_order_relaxed);
                            return true;
                        }
                        // Nothing may still read the region when the kernel path re-issues the chunk.
                        (void) cudaGetLastError();
                        (void) cudaStreamSynchronize(ctx->stream);
                        (void) cudaGetLastError();
                        if (!mWarnedCopyEngineFallback.exchange(true))
                        {
                            TLLM_LOG_WARNING(
                                "BounceTransport(%s): copy-engine scatter failed (%s) -> kernel scatter (warned once)",
                                mCtx.selfName.c_str(), cudaGetErrorString(ceErr));
                        }
                        return false;
                    };

                    if (mCtx.cfg.scatterCopyEngine && !orderRegistered)
                    {
                        copyEngineDone = tryCopyEngine();
                    }
                    else if (!orderRegistered && mCtx.useCopyEngineDma && rawPieces > 0)
                    {
                        auto const dmaBufs = dmaPlanBufs(ctx, static_cast<std::size_t>(rawPieces));
                        std::size_t idx = 0;
                        for (std::uint32_t i = 0; i < n; ++i)
                        {
                            auto const& e = job.entries[i];
                            std::uint64_t const srcBase = regionBase + e.bounceOffset;
                            for (std::uint32_t p = 0; p < e.count; ++p)
                            {
                                dmaBufs.srcs[idx] = static_cast<CUdeviceptr>(
                                    srcBase + static_cast<std::uint64_t>(p) * e.bounceStride);
                                dmaBufs.dsts[idx]
                                    = static_cast<CUdeviceptr>(e.dstAddr + static_cast<std::uint64_t>(p) * e.dstStride);
                                dmaBufs.sizes[idx] = static_cast<std::size_t>(e.pieceSize);
                                ++idx;
                            }
                        }
                        cudaError_t const dmaErr = launchPreparedDma(ctx, idx, ctx->stream);
                        if (dmaErr == cudaSuccess)
                        {
                            launchErr = cudaSuccess;
                            launchStream = ctx->stream;
                            eventRecorded = false;
                            dmaDone = true;
                            mCtx.dmaCopyOps.fetch_add(1, std::memory_order_relaxed);
                            if (!mCtx.loggedDmaScatter.exchange(true, std::memory_order_relaxed))
                            {
                                TLLM_LOG_INFO(
                                    "BounceTransport(%s): Copy-Engine DMA scatter engaged (cuMemcpyBatchAsync, "
                                    "zero SMs)",
                                    mCtx.selfName.c_str());
                            }
                        }
                        else if (dmaErr == cudaErrorNotSupported)
                        {
                            (void) cudaGetLastError();
                            if (!mCtx.warnedDmaFallback.exchange(true, std::memory_order_relaxed))
                            {
                                TLLM_LOG_WARNING(
                                    "BounceTransport(%s): cuMemcpyBatchAsync not supported -> falling back to "
                                    "batched-copy kernel",
                                    mCtx.selfName.c_str());
                            }
                        }
                        else
                        {
                            launchErr = dmaErr;
                            launchStream = ctx->stream;
                            eventRecorded = false;
                            dmaDone = true;
                        }
                    }

                    // Kernel scatter path: used for order-stream scatters, when DMA is disabled or
                    // unsupported, or when scatterCopyEngine falls back.
                    if (!copyEngineDone && !dmaDone)
                    {
                        std::size_t nTotal = 0;
                        std::uint64_t seen = 0;
                        for (std::uint32_t i = 0; i < n; ++i)
                        {
                            auto const& e = job.entries[i];
                            for (std::uint32_t p = 0; p < e.count; ++p)
                            {
                                ++seen;
                                nTotal += piecesFor(e.pieceSize,
                                    splitBudget(nTotal, static_cast<std::size_t>(rawPieces - seen), maxEntries));
                            }
                        }
                        if (nTotal > 0 && nTotal <= maxEntries)
                        {
                            auto const bufs = planBufs(ctx, nTotal);
                            std::size_t idx = 0;
                            seen = 0;
                            for (std::uint32_t i = 0; i < n; ++i)
                            {
                                auto const& e = job.entries[i];
                                for (std::uint32_t p = 0; p < e.count; ++p)
                                {
                                    ++seen;
                                    appendSplitInto(bufs, idx,
                                        regionBase + e.bounceOffset + static_cast<std::uint64_t>(p) * e.bounceStride,
                                        e.dstAddr + static_cast<std::uint64_t>(p) * e.dstStride, e.pieceSize,
                                        splitBudget(idx, static_cast<std::size_t>(rawPieces - seen), maxEntries));
                                }
                            }
                            // With the copy engines on, a scatter routed to the order stream that finds it
                            // cleared or capturing at launch takes the copy engines, not a kernel on
                            // ctx->stream that could wait for SMs a persistent forward grid holds; the
                            // private kernel remains their fallback.
                            bool orderUnavailable = false;
                            bool const copyEngineFallback = mCtx.cfg.scatterCopyEngine && orderRegistered;
                            launchErr = launchScatter(ctx, nTotal, launchStream, eventRecorded,
                                copyEngineFallback ? &orderUnavailable : nullptr);
                            if (orderUnavailable && !tryCopyEngine())
                            {
                                launchErr = launchScatter(ctx, nTotal, launchStream, eventRecorded);
                            }
                        }
                        else if (nTotal == 0)
                        {
                            launchErr = cudaSuccess; // empty plan: nothing to scatter (0 runs) -> vacuous success
                        }
                    }
                }
                else if (srcInBounds)
                {
                    // At least one destination is not covered by RegisteredVram: verify every piece
                    // against RegisteredVram (kVRAM) and VerifiedDramRegistry (DEVICEMAP kDRAM),
                    // splitting host pieces at cuMemHostRegister sub-slab boundaries and rejecting
                    // unregistered memory or gaps between registered slabs atomically before launch.
                    auto const visitSubPieces = [&](auto&& emit) -> bool
                    {
                        auto const& dramSlabs = dram->slabs();
                        auto const* const dramEnd = dramSlabs.data() + dramSlabs.size();
                        for (std::uint32_t i = 0; i < n; ++i)
                        {
                            auto const& e = job.entries[i];
                            std::uint64_t const srcBase = regionBase + e.bounceOffset;

                            if (vram->covers(e, deviceId))
                            {
                                for (std::uint32_t p = 0; p < e.count; ++p)
                                {
                                    emit(srcBase + static_cast<std::uint64_t>(p) * e.bounceStride,
                                        e.dstAddr + static_cast<std::uint64_t>(p) * e.dstStride, e.pieceSize,
                                        /*devDelta=*/0);
                                }
                                continue;
                            }

                            std::uint64_t runEnd = 0;
                            if (!computeScatterRunEnd(e, runEnd))
                            {
                                return false;
                            }

                            if (VerifiedDramSlab const* const runSlab = dram->findCoveringSlab(e.dstAddr);
                                runSlab != nullptr && (e.pieceSize > 0 ? runEnd <= runSlab->hi : runEnd < runSlab->hi))
                            {
                                for (std::uint32_t p = 0; p < e.count; ++p)
                                {
                                    emit(srcBase + static_cast<std::uint64_t>(p) * e.bounceStride,
                                        e.dstAddr + static_cast<std::uint64_t>(p) * e.dstStride, e.pieceSize,
                                        runSlab->devDelta);
                                }
                                continue;
                            }

                            for (std::uint32_t p = 0; p < e.count; ++p)
                            {
                                std::uint64_t const pieceSrc = srcBase + static_cast<std::uint64_t>(p) * e.bounceStride;
                                std::uint64_t const pieceDst = e.dstAddr + static_cast<std::uint64_t>(p) * e.dstStride;
                                BounceScatterRun const singlePiece{
                                    e.bounceOffset + static_cast<std::uint64_t>(p) * e.bounceStride, pieceDst, 0, 0,
                                    e.pieceSize, 1};
                                if (vram->covers(singlePiece, deviceId))
                                {
                                    emit(pieceSrc, pieceDst, e.pieceSize, /*devDelta=*/0);
                                    continue;
                                }
                                if (e.pieceSize == 0)
                                {
                                    if (dram->findCoveringSlab(pieceDst) == nullptr)
                                    {
                                        return false;
                                    }
                                    emit(pieceSrc, pieceDst, 0, /*devDelta=*/0);
                                    continue;
                                }
                                std::uint64_t const pieceEnd = pieceDst + e.pieceSize;
                                std::uint64_t srcCur = pieceSrc;
                                std::uint64_t dstCur = pieceDst;
                                VerifiedDramSlab const* slab = dram->findCoveringSlab(dstCur);
                                while (dstCur < pieceEnd)
                                {
                                    if (slab == nullptr || slab == dramEnd || dstCur < slab->lo || dstCur >= slab->hi)
                                    {
                                        return false;
                                    }
                                    std::uint64_t const subEnd = std::min(pieceEnd, slab->hi);
                                    auto const segBytes = static_cast<std::uint32_t>(subEnd - dstCur);
                                    emit(srcCur, dstCur, segBytes, slab->devDelta);
                                    srcCur += segBytes;
                                    dstCur = subEnd;
                                    if (dstCur < pieceEnd)
                                    {
                                        ++slab;
                                    }
                                }
                            }
                        }
                        return true;
                    };

                    std::size_t nSubPieces = 0;
                    bool splitOverflow = false;
                    dstInBounds = visitSubPieces(
                        [&](std::uint64_t, std::uint64_t, std::uint32_t, std::int64_t)
                        {
                            if (nSubPieces < maxEntries)
                            {
                                ++nSubPieces;
                            }
                            else
                            {
                                splitOverflow = true;
                            }
                        });
                    if (!dstInBounds)
                    {
                        TLLM_LOG_WARNING(
                            "BounceTransport(%s): peer %s rid=%llu chunk=%u: scatter destination outside the VRAM "
                            "or DEVICEMAP DRAM registered with this agent -> NACK",
                            mCtx.selfName.c_str(), job.peer.c_str(), static_cast<unsigned long long>(job.rid),
                            job.chunkIdx);
                    }
                    else if (splitOverflow)
                    {
                        TLLM_LOG_WARNING(
                            "BounceTransport(%s): peer %s rid=%llu chunk=%u: scatter after slab-boundary split "
                            "exceeds exec plan capacity %zu -> NACK",
                            mCtx.selfName.c_str(), job.peer.c_str(), static_cast<unsigned long long>(job.rid),
                            job.chunkIdx, maxEntries);
                    }
                    else
                    {
                        admitted = true;
                        bool dmaDone = false;
                        if (nSubPieces == 0)
                        {
                            launchErr = cudaSuccess;
                            dmaDone = true;
                        }
                        else if (mCtx.useCopyEngineDma && !orderRegistered)
                        {
                            auto const dmaBufs = dmaPlanBufs(ctx, nSubPieces);
                            std::size_t idx = 0;
                            (void) visitSubPieces(
                                [&](std::uint64_t subSrc, std::uint64_t subDst, std::uint32_t segBytes,
                                    std::int64_t devDelta)
                                {
                                    dmaBufs.srcs[idx] = static_cast<CUdeviceptr>(subSrc);
                                    dmaBufs.dsts[idx] = static_cast<CUdeviceptr>(applyDevDelta(subDst, devDelta));
                                    dmaBufs.sizes[idx] = static_cast<std::size_t>(segBytes);
                                    ++idx;
                                });
                            cudaError_t const dmaErr = launchPreparedDma(ctx, idx, ctx->stream);
                            if (dmaErr == cudaSuccess)
                            {
                                launchErr = cudaSuccess;
                                launchStream = ctx->stream;
                                eventRecorded = false;
                                dmaDone = true;
                                mCtx.dmaCopyOps.fetch_add(1, std::memory_order_relaxed);
                                if (!mCtx.loggedDmaScatter.exchange(true, std::memory_order_relaxed))
                                {
                                    TLLM_LOG_INFO(
                                        "BounceTransport(%s): Copy-Engine DMA scatter engaged (cuMemcpyBatchAsync, "
                                        "zero SMs)",
                                        mCtx.selfName.c_str());
                                }
                            }
                            else if (dmaErr == cudaErrorNotSupported)
                            {
                                (void) cudaGetLastError();
                                if (!mCtx.warnedDmaFallback.exchange(true, std::memory_order_relaxed))
                                {
                                    TLLM_LOG_WARNING(
                                        "BounceTransport(%s): cuMemcpyBatchAsync not supported -> falling back to "
                                        "batched-copy kernel",
                                        mCtx.selfName.c_str());
                                }
                            }
                            else
                            {
                                launchErr = dmaErr;
                                launchStream = ctx->stream;
                                eventRecorded = false;
                                dmaDone = true;
                            }
                        }

                        if (!dmaDone)
                        {
                            std::size_t nTotal = 0;
                            std::size_t seen = 0;
                            (void) visitSubPieces(
                                [&](std::uint64_t, std::uint64_t, std::uint32_t segBytes, std::int64_t)
                                {
                                    ++seen;
                                    nTotal += piecesFor(segBytes, splitBudget(nTotal, nSubPieces - seen, maxEntries));
                                });
                            if (nTotal > 0 && nTotal <= maxEntries)
                            {
                                auto const bufs = planBufs(ctx, nTotal);
                                std::size_t idx = 0;
                                seen = 0;
                                (void) visitSubPieces(
                                    [&](std::uint64_t subSrc, std::uint64_t subDst, std::uint32_t segBytes,
                                        std::int64_t devDelta)
                                    {
                                        ++seen;
                                        appendSplitInto(bufs, idx, subSrc, applyDevDelta(subDst, devDelta), segBytes,
                                            splitBudget(idx, nSubPieces - seen, maxEntries));
                                    });
                                launchErr = launchScatter(ctx, nTotal, launchStream, eventRecorded);
                            }
                            else if (nTotal == 0)
                            {
                                launchErr = cudaSuccess;
                            }
                        }
                    }
                }
            }
            cudaError_t syncErr = cudaSuccess;
            {
                // Sync leg: the actual GPU wait (kernel queueing + run time on the exec stream). It runs
                // after a reported launch failure too: the error may be a stale one from an earlier call
                // while the kernel did launch, and the guard must outlive any write to the destinations.
                BounceNvtxScope syncScope(kNvtxScatterSync, "scatterSync rid=%llu chunk=%u",
                    static_cast<unsigned long long>(job.rid), job.chunkIdx);
                syncErr = waitScatter(ctx, launchStream, eventRecorded);
            }
            destinationDrained = syncErr == cudaSuccess;
            bool const ok = admitted && launchErr == cudaSuccess && syncErr == cudaSuccess;
            if (!ok)
            {
                // Clear any non-sticky error so the next launch does not inherit it; a sticky
                // (context-level) error cannot be cleared and will surface on the next CUDA call.
                (void) cudaGetLastError();
                // srcInBounds=0: a run reads outside its granted region, or the runs exceed the piece cap (warned).
                // dstInBounds is checked only after those: 0 means a destination outside registered VRAM (warned).
                TLLM_LOG_WARNING(
                    "BounceTransport(%s): scatter failed (srcInBounds=%d dstInBounds=%d launch=%d sync=%d) rid=%llu "
                    "chunk=%u -> NACK, no ACK",
                    mCtx.selfName.c_str(), static_cast<int>(srcInBounds), static_cast<int>(dstInBounds),
                    static_cast<int>(launchErr), static_cast<int>(syncErr), static_cast<unsigned long long>(job.rid),
                    job.chunkIdx);
            }
            mCtx.exec->release(ctx); // kernel done (or failed) -> return the context
            ctx = nullptr;           // released: the exception handler must not release it again
            // ACK straight from the worker (ControlChannel::sendTo is thread-safe): the data IS at its
            // final dst here, and skipping the done-queue -> IO-thread hop shaves its drain latency off
            // the sender's ackWait critical path. Region bookkeeping (scheduler free / re-grant) still
            // goes through drainScatterDone on the IO thread. A failed scatter sends NO ACK — a false
            // ACK would tell the sender corrupt/absent data landed. Instead the worker sends a NACK
            // (also covering the plan-overflow rejection above) so the sender fails now rather than at
            // requestTimeoutMs.
            if (ok)
            {
                BounceNvtxScope ackScope(
                    kNvtxAckSend, "ackSend rid=%llu chunk=%u", static_cast<unsigned long long>(job.rid), job.chunkIdx);
                acked = true;
                mCtx.sendReply(job.peer, encodeAck(job.rid, job.requestToken, job.chunkIdx, job.offset));
            }
            else
            {
                nackSent = true;
                mCtx.sendReply(job.peer, encodeNack(job.rid, job.requestToken, job.chunkIdx, job.offset));
            }
            {
                std::lock_guard<std::mutex> lk(mDoneMu);
                mDone.push_back(ScatterDone{job.key, job.offset, destinationDrained});
                donePushed = true;
            }
        }
        catch (std::exception const& e)
        {
            recoverScatterJob(
                job, ctx, launchStream, eventRecorded, acked, nackSent, donePushed, destinationDrained, e.what());
        }
        catch (...)
        {
            recoverScatterJob(job, ctx, launchStream, eventRecorded, acked, nackSent, donePushed, destinationDrained,
                "non-std exception");
        }
    }
}

// ============================================================================
// BounceSender — [S] role
// ============================================================================

BounceSender::BounceSender(BounceContext& ctx)
    : mCtx(ctx)
{
}

std::shared_future<BounceResult> BounceSender::submit(
    TransferDescs const& srcDescs, TransferDescs const& dstDescs, std::string const& peer)
{
    auto promise = std::make_shared<std::promise<BounceResult>>();
    auto fut = promise->get_future().share();
    BounceTransferPlan plan;
    try
    {
        BounceNvtxScope planScope(kNvtxBuildPlan, "buildPlan nDesc=%zu", srcDescs.getDescs().size());
        plan = BounceTransferPlan::build(srcDescs, dstDescs, mCtx.cfg.maxChunkSizeBytes,
            std::max<std::size_t>(1024ULL, mCtx.cfg.maxChunkSizeBytes / 256ULL));
    }
    catch (std::exception const& e)
    {
        // The eligibility gate (shouldUseBounce) screens the plan's preconditions, so this is a
        // should-not-happen defense: resolve the future to FAILURE instead of letting the exception
        // unwind out of submit(). Bounce admission is final for a request — a failure here (or later
        // in the protocol) fails the transfer; there is deliberately no automatic re-submit on the
        // standard NIXL path, so a bounce-layer fault surfaces to the caller instead of being
        // silently absorbed as a slow success. Whether to retry is the caller's decision.
        TLLM_LOG_WARNING(
            "BounceTransport(%s): plan build for peer %s rejected: %s", mCtx.selfName.c_str(), peer.c_str(), e.what());
        promise->set_value({TransferState::kFAILURE, BounceFailReason::kPlanRejected, true});
        return fut;
    }
    auto const numChunks = static_cast<std::uint32_t>(plan.numChunks());
    if (numChunks == 0)
    {
        promise->set_value({TransferState::kSUCCESS, BounceFailReason::kNone});
        return fut;
    }

    // Per-chunk packed byte sizes: the receiver allocates a region of each size as it grants, so the
    // WANT both announces how many chunks we have and how big each one's bounce region must be.
    std::vector<std::uint32_t> chunkBytes(numChunks);
    for (std::uint32_t i = 0; i < numChunks; ++i)
    {
        chunkBytes[i] = static_cast<std::uint32_t>(plan.chunks()[i].packedBytes);
    }

    // An unregistered peer reads as the zero token, so the WANT below is refused unless `peer` is
    // registered with exactly the token read here.
    ReceiveToken const receiveToken = mCtx.registeredReceiveToken(peer).value_or(ReceiveToken{});
    RequestToken const requestToken = RequestToken::random();
    std::uint64_t const rid = mNextRid.fetch_add(1, std::memory_order_relaxed);
    std::uint64_t const planBytes = plan.totalBytes();
    {
        std::lock_guard<std::mutex> lk(mReqMu);
        Request req;
        req.peer = peer;
        req.receiveToken = receiveToken;
        req.requestToken = requestToken;
        req.numChunks = numChunks;
        req.plan = std::move(plan);
        req.promise = promise;
        req.lastProgress = std::chrono::steady_clock::now();
        req.nvtxReq = bounceRangeStart(kNvtxRequest, "req rid=%llu chunks=%u bytes=%llu",
            static_cast<unsigned long long>(rid), numChunks, static_cast<unsigned long long>(planBytes));
        // Ends at the FIRST GRANT (onGrant) — the credit-wait leg of the request.
        req.nvtxGrantWait
            = bounceRangeStart(kNvtxGrantWait, "grantWait rid=%llu", static_cast<unsigned long long>(rid));
        auto const it = mRequests.emplace(rid, std::move(req)).first;
        // Ask the receiver to grant a region for each chunk of this request flow. The WANT carries our
        // own control endpoint so the receiver can add a reply route to us (addReplyRoute) and send
        // GRANT/ACK back (self-bootstrap).
        // Sent under mReqMu, so the IO thread sees the request only once its WANT went out, and a
        // refused WANT fails a request with nothing posted.
        if (!mCtx.sendToRegisteredPeer(
                peer, receiveToken, encodeWant(rid, receiveToken, requestToken, chunkBytes, mCtx.localEndpoint())))
        {
            // `peer` is not registered, or was forgotten or re-registered since its token was read above.
            failRequest(rid, it->second, BounceFailReason::kPeerDropped);
            return fut;
        }
    }
    if (mCtx.cfg.enableEagerGather)
    {
        // Overlap the WANT->GRANT control round-trip with the gather: launch this request's first
        // chunks NOW instead of waiting for the GRANT (they were measured back-to-back at roughly
        // the same duration, so eager gather hides one of the two). Running the launch on the
        // caller's thread also keeps its prep cost off the IO thread. The exec streams live on our
        // device but the caller thread's current device is not guaranteed — pin it first (warn-only:
        // on failure the pump's CUDA calls fail and the request degrades to the classic GRANT path
        // or a deterministic failure, never a hang).
        TLLM_CUDA_CHECK_WARN(cudaSetDevice(mCtx.deviceId));
        std::lock_guard<std::mutex> lk(mReqMu);
        auto it = mRequests.find(rid);
        if (it != mRequests.end()) // a racing GRANT may have already pumped (or failed) the request
        {
            pumpRequest(rid, it->second);
        }
    }
    return fut;
}

void BounceSender::onGrant(std::string const& peer, BounceMsgHeader const& h, std::string const& blob)
{
    std::vector<BounceCreditEntry> credits;
    if (!decodeCredits(blob, h, credits))
    {
        return;
    }
    std::lock_guard<std::mutex> lk(mReqMu);
    auto it = mRequests.find(h.requestId);
    if (it == mRequests.end())
    {
        return; // late grant for a finished/cancelled request
    }
    Request& req = it->second;
    // A credit contains a peer-owned address. Never let anyone but the request's receiver redirect
    // this request's RDMA write, even if it guesses the request id.
    if (!acceptsReply(req.peer, req.requestToken, peer, h))
    {
        return;
    }
    bounceRangeEnd(req.nvtxGrantWait);     // first GRANT ends the credit-wait span (no-op on later GRANTs)
    bounceRangeEnd(req.nvtxCreditStarved); // a GRANT ends the current starvation period (pump may reopen one)
    for (auto const& credit : credits)
    {
        req.pendingCredits.push_back(credit);
    }
    pumpRequest(h.requestId, req);
}

bool BounceSender::abandonOnCreditMispair(
    std::uint64_t rid, Request& req, std::uint32_t chunkIdx, std::uint64_t packedBytes, std::uint32_t creditLen)
{
    // Credits pair with chunks by FIFO order, and the receiver sizes each granted region to
    // chunkBytes[chunkIdx] in WANT, so packedBytes always fits when the channel honors its FIFO
    // contract. A malformed or misordered GRANT would make us RDMA-write packedBytes into a smaller
    // region, overflowing into an adjacent flow's region on the peer. Detect that protocol violation
    // and abandon the flow rather than corrupt the peer: pumpRequest stops touching an abandoned
    // request, so once its pre-abandon in-flight chunks drain, lastProgress freezes and
    // checkTimeouts fails it within one requestTimeoutMs.
    if (packedBytes <= creditLen)
    {
        return false;
    }
    TLLM_LOG_WARNING(
        "BounceTransport(%s): rid=%llu chunk=%u packedBytes=%zu > granted region len=%u (GRANT "
        "mispair/reorder); abandoning flow",
        mCtx.selfName.c_str(), static_cast<unsigned long long>(rid), chunkIdx, static_cast<std::size_t>(packedBytes),
        static_cast<unsigned int>(creditLen));
    req.abandonReason = BounceFailReason::kProtocolError;
    req.pendingCredits.clear();
    return true;
}

void BounceSender::attachCredits(std::uint64_t rid, Request& req)
{
    // Credits pair with chunks strictly in order (the receiver serves the WANT size list FIFO), so
    // pendingCredits.front() is always chunk `nextCredit`'s credit. Attach parked credits to chunks
    // that eager gather already posted credit-less; chunks not yet posted keep their credit parked
    // for pumpRequest to consume at gather-launch time.
    while (!req.pendingCredits.empty() && req.nextCredit < req.nextPost)
    {
        BounceCreditEntry const& credit = req.pendingCredits.front();
        Posted* target = nullptr;
        for (auto& p : req.posted)
        {
            if (p.chunkIdx == req.nextCredit)
            {
                target = &p;
                break;
            }
        }
        if (target == nullptr || target->hasCredit)
        {
            // A posted chunk is only erased on ACK, and it can only be ACKed after consuming its
            // credit (nextCredit already passed it) — so a missing or already-credited target is a
            // protocol anomaly (dup GRANT after reconnect). Drop the credit, never mispair it.
            TLLM_LOG_WARNING("BounceTransport(%s): rid=%llu chunk=%u unexpected credit (dup GRANT?); dropping",
                mCtx.selfName.c_str(), static_cast<unsigned long long>(rid), req.nextCredit);
            req.pendingCredits.pop_front();
            req.nextCredit += 1;
            continue;
        }
        auto const& chunk = req.plan.chunks()[target->chunkIdx];
        if (abandonOnCreditMispair(rid, req, target->chunkIdx, chunk.packedBytes, credit.len))
        {
            return;
        }
        target->remoteHandle = credit.regionHandle;
        target->remoteAddr = credit.addr;
        target->remoteDevId = credit.devId;
        target->hasCredit = true;
        // Now credit-backed: its staging region stops counting against the eager budget.
        mCtx.scheduler.promoteLocal(target->localOffset);
        req.pendingCredits.pop_front();
        req.nextCredit += 1;
        req.lastProgress = std::chrono::steady_clock::now(); // forward progress: a chunk got its credit
    }
    if (req.nextCredit >= req.numChunks && !req.pendingCredits.empty())
    {
        // Over-grant: receiver handed more credits than we have chunks. Shouldn't happen under
        // the protocol (receiver grants at most numChunks). Log it — silently dropping would
        // mask an upstream bug and leak the receiver-side regions backing these credits.
        TLLM_LOG_WARNING("BounceTransport(%s): rid=%llu over-grant, dropping %zu extra credit(s)",
            mCtx.selfName.c_str(), static_cast<unsigned long long>(rid), req.pendingCredits.size());
        req.pendingCredits.clear();
    }
}

void BounceSender::pumpRequest(std::uint64_t rid, Request& req)
{
    if (req.abandonReason != BounceFailReason::kNone)
    {
        // Abandoned (GRANT mispair / plan overflow): stop attaching credits and launching gathers.
        // Chunks credited BEFORE the abandon still drain normally (drainGatherReady/onAck may refresh
        // lastProgress a bounded number of times), but no new credit can ever attach, so checkTimeouts
        // fails the request within one requestTimeoutMs of the last pre-abandon chunk's completion —
        // instead of being revived indefinitely by later GRANTs on a flow already known dead.
        // Drop credits a post-abandon GRANT parked (onGrant appends before calling here), keeping the
        // abandon sites' "no parked credits" invariant; they are plain POD, and the receiver reclaims
        // the regions behind them via the cancel that failRequest sends.
        req.pendingCredits.clear();
        return;
    }
    attachCredits(rid, req);
    // Re-checked in the loop condition: attachCredits (or a later iteration) may abandon mid-pass.
    while (req.abandonReason == BounceFailReason::kNone && req.nextPost < req.numChunks)
    {
        std::uint32_t const chunkIdx = req.nextPost;
        auto const& chunk = req.plan.chunks()[chunkIdx];
        // After attachCredits, a non-empty pendingCredits implies nextCredit == nextPost, i.e. the
        // front credit is exactly THIS chunk's credit.
        bool const haveCredit = !req.pendingCredits.empty();
        if (!haveCredit)
        {
            if (!mCtx.cfg.enableEagerGather)
            {
                break; // classic path: a chunk's gather starts only once its GRANT arrived
            }
            if (req.posted.size() >= mCtx.cfg.maxInflightChunksPerRequest)
            {
                break; // cap eager gathers by this request's configured in-flight chunk limit
            }
        }
        // Defensive pairing check BEFORE committing resources (see abandonOnCreditMispair).
        if (haveCredit && abandonOnCreditMispair(rid, req, chunkIdx, chunk.packedBytes, req.pendingCredits.front().len))
        {
            break;
        }
        // Non-blocking: borrow an exec context (cheap to return), then a gather-staging region sized
        // to this chunk from the SHARED arena. If either is unavailable, leave the credit parked and
        // bail; the IO loop retries via drainPendingPosts() once an ACK frees a region / context —
        // never blocks here, so an oversubscribed arena (many peers, or both roles) degrades to
        // backpressure, not deadlock. Credit-less (eager) staging is additionally capped by the
        // scheduler's eager budget (half the arena) so it can never starve incoming grants.
        ExecCtx* ctx = mCtx.exec->tryAcquire();
        if (ctx == nullptr)
        {
            break;
        }
        auto localOff = mCtx.scheduler.acquireLocal(chunk.packedBytes, /*eager=*/!haveCredit);
        if (!localOff)
        {
            mCtx.exec->release(ctx);
            break;
        }
        BounceCreditEntry credit{};
        if (haveCredit)
        {
            credit = req.pendingCredits.front();
            req.pendingCredits.pop_front();
            req.nextCredit += 1;
        }
        auto const nDesc = static_cast<std::uint32_t>(chunk.srcPtrs.size());
        // Covers plan-array prep + gather launch + event record (the synchronous launch cost;
        // the gather's GPU time is the async `gather` span ended in drainGatherReady).
        BounceNvtxScope gatherLaunchScope(kNvtxGatherLaunch, "gatherLaunch rid=%llu chunk=%u n=%u bytes=%llu",
            static_cast<unsigned long long>(rid), chunkIdx, nDesc, static_cast<unsigned long long>(chunk.packedBytes));
        auto const regionBase = mCtx.arena->baseAddr() + *localOff;
        std::size_t const maxEntries = maxPlanEntries(ctx);
        auto const buildAndLaunchKernelGather = [&]() -> std::pair<bool, cudaError_t>
        {
            // Coalescing in the plan can leave very large per-desc runs; split them so the copy
            // kernel keeps its one-thread-block-per-entry parallelism (bounded by scratch capacity).
            std::size_t nTotal = 0;
            for (std::uint32_t i = 0; i < nDesc; ++i)
            {
                nTotal += piecesFor(chunk.sizes[i], splitBudget(nTotal, nDesc - 1 - i, maxEntries));
            }
            if (nTotal > maxEntries)
            {
                return {false, cudaErrorInvalidValue};
            }
            auto const bufs = planBufs(ctx, nTotal);
            std::size_t idx = 0;
            for (std::uint32_t i = 0; i < nDesc; ++i)
            {
                appendSplitInto(bufs, idx, chunk.srcPtrs[i], regionBase + chunk.bounceOffsets[i], chunk.sizes[i],
                    splitBudget(idx, nDesc - 1 - i, maxEntries));
            }
            return {true, launchPrepared(ctx, nTotal, mCtx.cfg.useZeroCopyArguments, ctx->stream)};
        };

        bool planFits = true;
        cudaError_t gatherErr = cudaSuccess;
        if (mCtx.useCopyEngineDma)
        {
            if (nDesc > maxEntries)
            {
                planFits = false;
            }
            else
            {
                auto const dmaBufs = dmaPlanBufs(ctx, nDesc);
                for (std::uint32_t i = 0; i < nDesc; ++i)
                {
                    dmaBufs.srcs[i] = static_cast<CUdeviceptr>(chunk.srcPtrs[i]);
                    dmaBufs.dsts[i] = static_cast<CUdeviceptr>(regionBase + chunk.bounceOffsets[i]);
                    dmaBufs.sizes[i] = static_cast<std::size_t>(chunk.sizes[i]);
                }
                gatherErr = launchPreparedDma(ctx, nDesc, ctx->stream);
                if (gatherErr == cudaSuccess)
                {
                    mCtx.dmaCopyOps.fetch_add(1, std::memory_order_relaxed);
                    if (!mCtx.loggedDmaGather.exchange(true, std::memory_order_relaxed))
                    {
                        TLLM_LOG_INFO(
                            "BounceTransport(%s): Copy-Engine DMA gather engaged (cuMemcpyBatchAsync, zero SMs)",
                            mCtx.selfName.c_str());
                    }
                }
                else if (gatherErr == cudaErrorNotSupported)
                {
                    (void) cudaGetLastError();
                    if (!mCtx.warnedDmaFallback.exchange(true, std::memory_order_relaxed))
                    {
                        TLLM_LOG_WARNING(
                            "BounceTransport(%s): cuMemcpyBatchAsync not supported -> falling back to batched-copy "
                            "kernel",
                            mCtx.selfName.c_str());
                    }
                    std::tie(planFits, gatherErr) = buildAndLaunchKernelGather();
                }
            }
        }
        else
        {
            std::tie(planFits, gatherErr) = buildAndLaunchKernelGather();
        }
        // Capacity guard: planBufs/dmaPlanBufs are capacity-unchecked, so writing more than
        // maxEntries would overflow the pinned/scratch plan buffers. Fail the flow rather than
        // corrupt the heap.
        if (!planFits)
        {
            TLLM_LOG_WARNING(
                "BounceTransport(%s): rid=%llu chunk=%u plan entries exceed exec capacity %zu; abandoning flow",
                mCtx.selfName.c_str(), static_cast<unsigned long long>(rid), chunkIdx, maxEntries);
            mCtx.exec->release(ctx);
            mCtx.sendGrants(mCtx.scheduler.releaseLocal(*localOff));
            req.abandonReason = BounceFailReason::kProtocolError;
            // Abandon: pumpRequest ignores the request from now on; once its in-flight chunks
            // drain, lastProgress freezes and checkTimeouts fails it within one requestTimeoutMs.
            req.pendingCredits.clear();
            break;
        }
        // Record an event for gather completion and DEFER the write. The gather must finish before
        // NIXL reads the region, but on a shared GPU the gather can be delayed behind model kernels
        // — blocking the IO thread on cudaStreamSynchronize here would stall the whole reactor
        // (no recv/poll/ACK) for that delay. Instead drainGatherReady() polls this event and posts
        // the write only once the gather is done (NIXL's postXferReq is not stream-ordered anyway).
        // The rule has no exception: even failRequest parks a still-gathering chunk (mOrphanGather)
        // and drainOrphanGather() recycles its region once cudaStreamQuery reports the exec stream idle.
        cudaError_t const recordErr = cudaEventRecord(ctx->event, ctx->stream);
        bool const gatherFailed = (gatherErr != cudaSuccess || recordErr != cudaSuccess);
        if (gatherFailed)
        {
            // If the launch or the event-record failed we must NOT trust the event: an event never
            // successfully recorded queries as "complete", which would make drainGatherReady post a
            // write of an UN-gathered region (garbage). Clear any non-sticky error so the next launch
            // does not inherit it (a sticky, context-level error cannot be cleared and will surface on
            // the next CUDA call) and flag the Posted so drainGatherReady fails the request
            // deterministically (parked by failRequest, recycled by drainOrphanGather).
            (void) cudaGetLastError();
            TLLM_LOG_WARNING("BounceTransport(%s): gather launch/record failed (launch=%d record=%d) rid=%llu chunk=%u",
                mCtx.selfName.c_str(), static_cast<int>(gatherErr), static_cast<int>(recordErr),
                static_cast<unsigned long long>(rid), chunkIdx);
        }
        Posted p;
        p.chunkIdx = chunkIdx;
        p.localOffset = *localOff;
        p.ctx = ctx;
        p.hasCredit = haveCredit;
        if (haveCredit)
        {
            p.remoteHandle = credit.regionHandle;
            p.remoteAddr = credit.addr;
            p.remoteDevId = credit.devId;
        }
        p.writeBytes = static_cast<std::uint32_t>(chunk.packedBytes);
        // Gather in flight; the write is issued later by drainGatherReady once the event signals. If
        // the gather launch/record failed, go straight to GatherFailed so drainGatherReady fails the
        // request without ever trusting the (un)recorded event.
        p.state = gatherFailed ? PostState::GatherFailed : PostState::Gathering;
        if (!gatherFailed)
        {
            p.nvtxGather = bounceRangeStart(kNvtxGather, "gather rid=%llu chunk=%u bytes=%llu",
                static_cast<unsigned long long>(rid), chunkIdx, static_cast<unsigned long long>(chunk.packedBytes));
        }
        req.posted.push_back(std::move(p));
        req.nextPost += 1;
        req.lastProgress = std::chrono::steady_clock::now(); // forward progress: a chunk's gather launched
    }
    // Reconcile the pipeline-starvation NVTX spans after every pump pass (perf visibility only):
    // - creditStarved: every granted credit is consumed but chunks still lack one -> the flow is
    //   waiting on the receiver's next re-GRANT (with eager gather a chunk may be posted yet still
    //   credit-less). Ended in onGrant, so each wait period is its own range.
    // - arenaStarved: exited the loop with credits still parked -> blocked on LOCAL resources (gather
    //   region / exec ctx). One continuous range per park period, ended here once the park drains.
    // Both are idempotent across repeated pump attempts (drainPendingPosts retries every IO pass).
    if (req.pendingCredits.empty())
    {
        bounceRangeEnd(req.nvtxArenaStarved);
        if (req.nextCredit < req.numChunks && req.nvtxCreditStarved == 0)
        {
            req.nvtxCreditStarved = bounceRangeStart(kNvtxCreditStarved, "creditStarved rid=%llu posted=%u/%u",
                static_cast<unsigned long long>(rid), req.nextPost, req.numChunks);
        }
    }
    else if (req.nvtxArenaStarved == 0)
    {
        req.nvtxArenaStarved = bounceRangeStart(kNvtxArenaStarved, "arenaStarved rid=%llu parked=%zu",
            static_cast<unsigned long long>(rid), req.pendingCredits.size());
    }
}

void BounceSender::drainPendingPosts()
{
    std::lock_guard<std::mutex> lk(mReqMu);
    for (auto& [rid, req] : mRequests)
    {
        // Retry parked credits, and (with eager gather) chunks that couldn't start earlier because
        // the arena/ExecPool/eager budget was exhausted — ACKs may have freed resources since.
        if (!req.pendingCredits.empty() || (mCtx.cfg.enableEagerGather && req.nextPost < req.numChunks))
        {
            pumpRequest(rid, req);
        }
    }
}

bool BounceSender::drainGatherReady()
{
    std::lock_guard<std::mutex> lk(mReqMu);
    bool didWork = false;
    std::vector<std::uint64_t> toFail;
    for (auto& [rid, req] : mRequests)
    {
        for (auto& p : req.posted)
        {
            if (p.state == PostState::Writing || p.state == PostState::Sent || p.state == PostState::DataRefused)
            {
                continue; // gather already done + write issued
            }
            if (p.state == PostState::GatherFailed)
            {
                // Gather launch / event-record failed in pumpRequest -> never trust the event; fail.
                toFail.push_back(rid);
                break;
            }
            if (p.state == PostState::Gathering)
            {
                // Poll the gather event (non-blocking).
                cudaError_t const ev = cudaEventQuery(p.ctx->event);
                if (ev == cudaErrorNotReady)
                {
                    continue; // gather still running (possibly delayed behind other GPU work) — no block
                }
                if (ev != cudaSuccess)
                {
                    // Gather kernel / stream error -> fail the request deterministically (never hang).
                    (void) cudaGetLastError();
                    toFail.push_back(rid);
                    break;
                }
                // Gather done — return the exec context immediately for another chunk to reuse (the
                // write path never needs it: postXferReq is not stream-ordered). The region stays
                // held until ACK.
                bounceRangeEnd(p.nvtxGather);
                mCtx.exec->release(p.ctx);
                p.ctx = nullptr;
                p.state = PostState::Gathered;
                didWork = true;
            }
            // state == Gathered: issue the RDMA write once the credit is here (an eagerly-gathered
            // chunk may finish before its GRANT arrives; it then waits in place until attachCredits
            // fills in the remote target).
            if (!p.hasCredit)
            {
                continue;
            }
            p.nvtxWrite = bounceRangeStart(kNvtxNixlWrite, "nixlWrite rid=%llu chunk=%u bytes=%u",
                static_cast<unsigned long long>(rid), p.chunkIdx, p.writeBytes);
            {
                // One already-final (src, dst) pair — the remote address came from the credit, so
                // this goes through the agent's below-the-splitter primitive, not the public path.
                // A nullptr result (submission failure, logged by the agent) polls as kFAILURE.
                TransferDescs const src{MemoryType::kVRAM,
                    {MemoryDesc{reinterpret_cast<std::uintptr_t>(mCtx.arena->at(p.localOffset)), p.writeBytes,
                        static_cast<std::uint32_t>(mCtx.deviceId)}}};
                TransferDescs const dst{MemoryType::kVRAM, {MemoryDesc{p.remoteAddr, p.writeBytes, p.remoteDevId}}};
                p.xfer = mCtx.agent.postXferRequest(TransferOp::kWRITE, src, dst, req.peer, std::nullopt);
            }
            p.state = PostState::Writing;
            didWork = true;
            req.lastProgress = std::chrono::steady_clock::now(); // forward progress: a chunk was posted
        }
    }
    for (auto rid : toFail)
    {
        auto it = mRequests.find(rid);
        if (it != mRequests.end())
        {
            failRequest(rid, it->second, BounceFailReason::kGatherFailed);
            didWork = true;
        }
    }
    return didWork;
}

bool BounceSender::pollSenderHandles()
{
    std::lock_guard<std::mutex> lk(mReqMu);
    bool didWork = false;
    std::vector<std::pair<std::uint64_t, BounceFailReason>> toFail;
    for (auto& [rid, req] : mRequests)
    {
        for (auto& p : req.posted)
        {
            if (p.state != PostState::Writing)
            {
                continue; // still gathering (drainGatherReady handles it) or DATA already sent
            }
            // wait(0) is one non-blocking status query: IN_PROGRESS / SUCCESS / FAILURE.
            // A failed post left p.xfer null -> report FAILURE.
            TransferState const st = p.xfer != nullptr ? p.xfer->wait(0) : TransferState::kFAILURE;
            if (st == TransferState::kSUCCESS)
            {
                // End the write span BEFORE building the DATA message so nixlWrite measures only the
                // RDMA in-flight time; the DATA build/encode/enqueue cost gets its own span (it used
                // to hide inside nixlWrite).
                bounceRangeEnd(p.nvtxWrite);
                auto const& chunk = req.plan.chunks()[p.chunkIdx];
                // The DATA scatter plan is the chunk's COALESCED run list (built once at plan time):
                // same bytes, but typically orders of magnitude fewer entries than the per-desc view
                // — this message sits on the ACK critical path. Sent as-is, no per-send rebuild.
                auto const nRuns = static_cast<std::uint32_t>(chunk.scatterRuns.size());
                bool dataSent = false;
                {
                    BounceNvtxScope dataScope(kNvtxDataSend, "dataSend rid=%llu chunk=%u n=%u bytes=%zu",
                        static_cast<unsigned long long>(rid), p.chunkIdx, nRuns,
                        static_cast<std::size_t>(nRuns) * sizeof(BounceScatterRun));
                    dataSent = mCtx.sendToRegisteredPeer(req.peer, req.receiveToken,
                        encodeData(rid, req.receiveToken, req.requestToken, p.chunkIdx, req.numChunks, p.remoteHandle,
                            chunk.scatterRuns));
                }
                if (!p.xfer->release())
                {
                    // The write is terminal, so progress is safe; the status object keeps the
                    // handle and its destructor retries the backend release.
                    TLLM_LOG_WARNING("BounceTransport(%s): terminal write handle release deferred rid=%llu chunk=%u",
                        mCtx.selfName.c_str(), static_cast<unsigned long long>(rid), p.chunkIdx);
                }
                p.xfer.reset();
                if (!dataSent)
                {
                    p.state = PostState::DataRefused;
                    toFail.emplace_back(rid, BounceFailReason::kPeerDropped);
                    break;
                }
                p.state = PostState::Sent;
                p.nvtxAckWait = bounceRangeStart(
                    kNvtxAckWait, "ackWait rid=%llu chunk=%u", static_cast<unsigned long long>(rid), p.chunkIdx);
                didWork = true;
            }
            else if (st == TransferState::kFAILURE)
            {
                toFail.emplace_back(rid, BounceFailReason::kWriteFailed);
                break;
            }
        }
    }
    for (auto const& [rid, reason] : toFail)
    {
        auto it = mRequests.find(rid);
        if (it != mRequests.end())
        {
            failRequest(rid, it->second, reason);
            didWork = true;
        }
    }
    return didWork;
}

void BounceSender::onNack(std::string const& peer, BounceMsgHeader const& h)
{
    std::lock_guard<std::mutex> lk(mReqMu);
    auto it = mRequests.find(h.requestId);
    if (it == mRequests.end())
    {
        // Expected late arrival: the request already failed / was cancelled (e.g. a scatter NACK
        // racing the timeout or a second chunk's NACK after the first one failed it).
        TLLM_LOG_DEBUG("BounceTransport(%s): dropping NACK for unknown rid=%llu chunk=%u", mCtx.selfName.c_str(),
            static_cast<unsigned long long>(h.requestId), h.chunkIdx);
        return;
    }
    Request& req = it->second;
    if (!acceptsReply(req.peer, req.requestToken, peer, h))
    {
        return;
    }
    // Same terminal path as a failed RDMA write (pollSenderHandles): failRequest resolves the future,
    // recycles/defers the staging regions and sends the cancel that reclaims the receiver's regions.
    failRequest(h.requestId, req, BounceFailReason::kPeerNack);
}

void BounceSender::onDrainAck(std::string const& peer, BounceMsgHeader const& h)
{
    std::lock_guard<std::mutex> lk(mReqMu);
    auto const pending = mAwaitingDrain.find(h.requestId);
    if (pending == mAwaitingDrain.end() || !acceptsReply(pending->second.peer, pending->second.requestToken, peer, h))
    {
        return;
    }
    if (h.payloadBytes == 0 && !mPendingCancel.contains(h.requestId))
    {
        if (auto drain = pending->second.drain.lock())
        {
            drain->completion.set_value(true);
        }
        mAwaitingDrain.erase(pending);
    }
}

void BounceSender::onAck(std::string const& peer, BounceMsgHeader const& h)
{
    // Starts BEFORE taking mReqMu: the span exposes ACK-processing latency INCLUDING lock wait —
    // pumpRequest holds mReqMu during gather launches, so a long onAck here means the ACK stalled
    // behind another flow's launch prep.
    BounceNvtxScope ackScope(
        kNvtxOnAck, "onAck rid=%llu chunk=%u", static_cast<unsigned long long>(h.requestId), h.chunkIdx);
    std::lock_guard<std::mutex> lk(mReqMu);
    auto it = mRequests.find(h.requestId);
    if (it == mRequests.end())
    {
        return;
    }
    Request& req = it->second;
    if (!acceptsReply(req.peer, req.requestToken, peer, h))
    {
        return;
    }
    bool found = false;
    for (auto pit = req.posted.begin(); pit != req.posted.end(); ++pit)
    {
        // Only a Sent chunk has finished reading its local staging region and may recycle it on ACK.
        if (pit->chunkIdx == h.chunkIdx && pit->remoteHandle == h.regionHandle && pit->state == PostState::Sent)
        {
            bounceRangeEnd(pit->nvtxAckWait);
            // Return the gather-staging region to the shared arena; re-schedule may hand the freed
            // bytes to a waiting remote flow.
            mCtx.sendGrants(mCtx.scheduler.releaseLocal(pit->localOffset));
            req.posted.erase(pit);
            found = true;
            break;
        }
    }
    if (!found)
    {
        TLLM_LOG_WARNING("BounceTransport(%s): dropping stale/invalid ACK peer=%s rid=%llu chunk=%u region=%llu",
            mCtx.selfName.c_str(), peer.c_str(), static_cast<unsigned long long>(h.requestId), h.chunkIdx,
            static_cast<unsigned long long>(h.regionHandle));
        // Duplicate / unknown ACK (zmq reconnect, retransmit). Do NOT count it — an over-count
        // could push acked past numChunks and resolve SUCCESS before all chunks actually landed.
        return;
    }
    req.acked += 1;
    req.lastProgress = std::chrono::steady_clock::now(); // forward progress: a chunk was ACKed
    if (req.acked >= req.numChunks)
    {
        bounceRangeEnd(req.nvtxGrantWait);
        bounceRangeEnd(req.nvtxCreditStarved);
        bounceRangeEnd(req.nvtxArenaStarved);
        bounceRangeEnd(req.nvtxReq);
        try
        {
            req.promise->set_value({TransferState::kSUCCESS, BounceFailReason::kNone});
        }
        catch (...)
        {
            // set_value throws std::future_error ONLY if the promise is already satisfied — a benign
            // double-resolve (a request resolves exactly once); intentionally ignored, not a failure.
        }
        mRequests.erase(it);
    }
}

void BounceSender::checkTimeouts()
{
    if (mCtx.cfg.requestTimeoutMs <= 0)
    {
        // Defensive only: the config layer rejects request_timeout_ms <= 0 (abandoned-flow
        // resolution and the receiver lease both hang off this timer), so this is reachable only
        // through a directly-constructed BounceConfig.
        return;
    }
    auto const now = std::chrono::steady_clock::now();
    auto const limit = std::chrono::milliseconds(mCtx.cfg.requestTimeoutMs);
    std::vector<std::uint64_t> stuck;
    {
        std::lock_guard<std::mutex> lk(mReqMu);
        std::erase_if(mAwaitingDrain, [](auto const& entry) { return entry.second.drain.expired(); });
        for (auto& [rid, req] : mRequests)
        {
            if (now - req.lastProgress > limit)
            {
                stuck.push_back(rid);
            }
        }
        for (auto rid : stuck)
        {
            auto it = mRequests.find(rid);
            if (it != mRequests.end())
            {
                // Peer never granted or stopped making progress (unreachable / not bounce-ready /
                // congested). Fail the request so wait() returns FAILURE instead of hanging.
                failRequest(rid, it->second, BounceFailReason::kNoProgressTimeout);
            }
        }
    }
}

bool BounceSender::drainOrphanLocal()
{
    if (mOrphanLocal.empty())
    {
        return false;
    }
    bool didWork = false;
    std::vector<OrphanLocal> keep;
    keep.reserve(mOrphanLocal.size());
    for (auto& o : mOrphanLocal)
    {
        if (o.xfer != nullptr && o.xfer->wait(0) == TransferState::kIN_PROGRESS)
        {
            // Warn once when an orphaned write outlives requestTimeoutMs: nothing gives up on it
            // (the NIC may still read the region), but an operator should know the region is held.
            auto const ageMs
                = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - o.since)
                      .count();
            if (!o.warned && ageMs >= mCtx.cfg.requestTimeoutMs)
            {
                o.warned = true;
                TLLM_LOG_WARNING(
                    "BounceTransport(%s): orphaned RDMA write rid=%llu region offset=%llu has not reached "
                    "a terminal state after %lld ms; staging region held until it does",
                    mCtx.selfName.c_str(), static_cast<unsigned long long>(o.rid),
                    static_cast<unsigned long long>(o.offset), static_cast<long long>(ageMs));
            }
            keep.push_back(std::move(o)); // write still in flight -> the NIC may still read the region; wait
            continue;
        }
        // Terminal (Done or Failed): the NIC is finished with the region (source AND the receiver's
        // destination) -> recycle the local source now.
        if (o.xfer != nullptr && !o.xfer->release())
        {
            // The write is terminal, so recycling is safe; only the backend handle remains retained
            // (the status object's destructor retries the release).
            TLLM_LOG_WARNING("BounceTransport(%s): terminal orphan handle release deferred rid=%llu",
                mCtx.selfName.c_str(), static_cast<unsigned long long>(o.rid));
        }
        mCtx.sendGrants(mCtx.scheduler.releaseLocal(o.offset));
        didWork = true;
    }
    mOrphanLocal.swap(keep);
    // Send any deferred cancel whose flow now has NO in-flight write left: the receiver may safely
    // reclaim its regions (the writes have landed/failed, no more DMA targets them).
    for (auto it = mPendingCancel.begin(); it != mPendingCancel.end();)
    {
        std::uint64_t const rid = it->first;
        bool const stillInFlight = std::any_of(
            mOrphanLocal.begin(), mOrphanLocal.end(), [rid](OrphanLocal const& o) { return o.rid == rid; });
        if (stillInFlight)
        {
            ++it;
            continue;
        }
        sendCancel(rid, it->second);
        it = mPendingCancel.erase(it);
        didWork = true;
    }
    return didWork;
}

void BounceSender::sendCancel(std::uint64_t rid, PendingCancel const& cancel)
{
    mCtx.sendToRegisteredPeer(cancel.peer, cancel.receiveToken,
        encodeCancel(rid, cancel.receiveToken, cancel.requestToken, mCtx.localEndpoint()));
}

bool BounceSender::drainOrphanGather()
{
    if (mOrphanGather.empty())
    {
        return false;
    }
    bool didWork = false;
    std::vector<OrphanGather> keep;
    keep.reserve(mOrphanGather.size());
    for (auto& o : mOrphanGather)
    {
        // Non-blocking poll of the exec STREAM, not the event: a GatherFailed chunk may have a
        // successfully launched kernel whose cudaEventRecord failed, so only the stream tells us when
        // the region is no longer being written. A held ExecCtx stream carries only this chunk's work.
        cudaError_t const st = cudaStreamQuery(o.ctx->stream);
        if (st == cudaErrorNotReady)
        {
            // Warn once when an orphaned gather outlives requestTimeoutMs: nothing gives up on it
            // (the kernel may still write the region), but an operator should know the region is held.
            // A never-completing gather keeps busy() true (0 ms poll with the 50 us backoff) until
            // process exit.
            auto const ageMs
                = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - o.since)
                      .count();
            if (!o.warned && ageMs >= mCtx.cfg.requestTimeoutMs)
            {
                o.warned = true;
                TLLM_LOG_WARNING(
                    "BounceTransport(%s): orphaned gather rid=%llu region offset=%llu has not completed after "
                    "%lld ms; staging region held until it does",
                    mCtx.selfName.c_str(), static_cast<unsigned long long>(o.rid),
                    static_cast<unsigned long long>(o.localOffset), static_cast<long long>(ageMs));
            }
            keep.push_back(o); // kernel may still be writing the region -> wait
            continue;
        }
        if (st != cudaSuccess)
        {
            // A non-NotReady error here is most likely a sticky async kernel fault, which
            // cudaGetLastError cannot clear (the clear only helps a non-sticky one): the WARNING is the
            // signal. The region is recycled only because the request already failed — nothing
            // consumes its content. For a sticky launch failure this WARNING duplicates the one
            // pumpRequest already emitted (acceptable: this second one names the region).
            (void) cudaGetLastError();
            TLLM_LOG_WARNING("BounceTransport(%s): orphaned gather rid=%llu ended with CUDA error %s",
                mCtx.selfName.c_str(), static_cast<unsigned long long>(o.rid), cudaGetErrorString(st));
        }
        mCtx.exec->release(o.ctx);
        mCtx.sendGrants(mCtx.scheduler.releaseLocal(o.localOffset));
        didWork = true;
    }
    mOrphanGather.swap(keep);
    return didWork;
}

bool BounceSender::acceptsReply(
    std::string const& requestPeer, RequestToken const& requestToken, std::string const& from, BounceMsgHeader const& h)
{
    auto const type = static_cast<BounceMsgType>(h.msgType);
    // The token first: the wrong-peer warning below is not throttled, so only a holder of the token reaches it.
    if (h.requestToken != requestToken)
    {
        mCtx.warnUnauthorized(type, "the request token is not its request's");
        return false;
    }
    if (from != requestPeer)
    {
        TLLM_LOG_WARNING("BounceTransport(%s): dropping wrong-peer reply type=%u peer=%s expected=%s rid=%llu chunk=%u",
            mCtx.selfName.c_str(), static_cast<unsigned>(type), from.c_str(), requestPeer.c_str(),
            static_cast<unsigned long long>(h.requestId), h.chunkIdx);
        return false;
    }
    return true;
}

void BounceSender::failRequest(std::uint64_t rid, Request& req, BounceFailReason reason)
{
    // An abandoned flow (GRANT mispair / plan overflow) reaches here through the timeout path;
    // report the specific abandon cause, not the generic timeout.
    if (req.abandonReason != BounceFailReason::kNone)
    {
        reason = req.abandonReason;
    }
    // The one log line every sender-side failure passes through (timeout, peer drop, write/gather
    // failure) — keep it WARNING and keep the progress context.
    TLLM_LOG_WARNING("BounceTransport(%s): request FAILED rid=%llu peer=%s reason=\"%s\" chunks acked=%u posted=%u/%u",
        mCtx.selfName.c_str(), static_cast<unsigned long long>(rid), req.peer.c_str(), toString(reason), req.acked,
        req.nextPost, req.numChunks);
    // Release in-flight transfer handles and return each gather-staging region to the shared arena —
    // but only once nothing is still touching the region's memory, else recycling races a live DMA.
    // Nothing here blocks on the GPU or the NIC (this runs on the IO thread, commonly from onNack):
    //   - Writing: the RDMA write may still be reading the region as its source. Defer to mOrphanLocal;
    //     drainOrphanLocal() releases the xfer + region once poll() is terminal.
    //   - Gathering / GatherFailed: our gather kernel may still be WRITING the region (an abandoned
    //     gather would scribble a re-granted region — the write is not ordered against the new owner;
    //     GatherFailed includes "launch OK, event-record failed", so its event cannot be trusted but
    //     its stream can). Park it in mOrphanGather; drainOrphanGather() returns the ctx + region once
    //     cudaStreamQuery(ctx->stream) reports the stream idle.
    //   - Gathered: gather done (event observed), ctx already returned -> recycle now.
    //   - Sent / DataRefused: write landed (poll==kDone), xfer already released in pollSenderHandles,
    //     NIC done reading -> recycle now.
    auto const mayScatter = std::any_of(
        req.posted.begin(), req.posted.end(), [](auto const& chunk) { return chunk.state == PostState::Sent; });
    BounceResult result{TransferState::kFAILURE, reason, !mayScatter};
    if (mayScatter)
    {
        result.remoteDrain = std::make_shared<BounceDrain>();
        mAwaitingDrain.try_emplace(rid, PendingDrain{req.peer, req.requestToken, result.remoteDrain});
    }
    bool deferredWrite = false;
    for (auto& p : req.posted)
    {
        // Close this chunk's NVTX spans (whichever leg it died in); 0 handles are no-ops.
        bounceRangeEnd(p.nvtxGather);
        bounceRangeEnd(p.nvtxWrite);
        bounceRangeEnd(p.nvtxAckWait);
        if (p.state == PostState::Writing)
        {
            mOrphanLocal.push_back(
                OrphanLocal{std::move(p.xfer), p.localOffset, rid, std::chrono::steady_clock::now(), false});
            deferredWrite = true;
            continue;         // do NOT release xfer or recycle the region yet
        }
        if (p.ctx != nullptr) // Gathering or GatherFailed: the exec stream may still write the region
        {
            mOrphanGather.push_back(
                OrphanGather{p.ctx, p.localOffset, rid, std::chrono::steady_clock::now(), /*warned=*/false});
            p.ctx = nullptr;
            continue; // do NOT release ctx or recycle the region yet
        }
        mCtx.sendGrants(mCtx.scheduler.releaseLocal(p.localOffset));
    }
    // Retract the credit request so the receiver stops holding/granting for it. If any RDMA write is
    // still in flight it is landing on the receiver's region; sending the cancel NOW would let the
    // receiver reclaim+re-grant that region under the write -> corruption. Defer the cancel until the
    // flow's writes drain (drainOrphanLocal sends it). With no in-flight write, send it immediately.
    PendingCancel const cancel{req.peer, req.receiveToken, req.requestToken};
    if (deferredWrite)
    {
        mPendingCancel[rid] = cancel;
    }
    else
    {
        sendCancel(rid, cancel);
    }
    bounceRangeEnd(req.nvtxGrantWait);
    bounceRangeEnd(req.nvtxCreditStarved);
    bounceRangeEnd(req.nvtxArenaStarved);
    bounceRangeEnd(req.nvtxReq);
    try
    {
        req.promise->set_value(std::move(result));
    }
    catch (...)
    {
        // set_value throws std::future_error ONLY if the promise is already satisfied — a benign
        // double-resolve (a request resolves exactly once); intentionally ignored, not a failure.
    }
    mRequests.erase(rid);
}

void BounceSender::forget(std::string const& peer)
{
    // Fail any in-flight request targeting the gone peer so its wait() returns.
    std::lock_guard<std::mutex> lk(mReqMu);
    std::vector<std::uint64_t> toFail;
    for (auto const& [rid, req] : mRequests)
    {
        if (req.peer == peer)
        {
            toFail.push_back(rid);
        }
    }
    for (auto rid : toFail)
    {
        auto it = mRequests.find(rid);
        if (it != mRequests.end())
        {
            failRequest(rid, it->second, BounceFailReason::kPeerDropped);
        }
    }
}

void BounceSender::failAll()
{
    // Fail any still-pending requests so no submit() future hangs, releasing their in-flight
    // transfer handles first (same handle-leak fix as failRequest). Called after the device has been
    // synced and the IO thread joined, so no lock contention — but keep mReqMu for consistency.
    // cudaDeviceSynchronize covers only local kernels, NOT the NIC: TransferStatus::release() cannot
    // reliably cancel a posted NIXL write (UCX's release issues ucp_request_cancel, which acts only on
    // tag-matching receives, and returns success regardless; libfabric's release is a no-op), so an
    // outbound write may still be READING the arena when ~NixlBounceState frees it. The only
    // protection is to wait for those writes to reach a terminal state — bounded by a fixed
    // kShutdownWriteDrainMs so a dead peer cannot hang teardown — and warn once if some are
    // still in flight past the deadline. The once-retry of failed releases below is kept only as a
    // cheap guard for other backends. This bounded wait runs while NixlTransferAgent::shutdown holds
    // mLock, which is acceptable at teardown. It covers OUTBOUND writes only: inbound writes into
    // regions we granted can neither be waited on nor revoked — deregistration invalidates the rkey and
    // the process is exiting (the same exposure as KV-pool deregistration).
    std::lock_guard<std::mutex> lk(mReqMu);
    {
        std::vector<TransferStatus*> inFlight;
        for (auto& [rid, req] : mRequests)
        {
            for (auto& p : req.posted)
            {
                if (p.state == PostState::Writing && p.xfer != nullptr)
                {
                    inFlight.push_back(p.xfer.get());
                }
            }
        }
        for (auto& o : mOrphanLocal)
        {
            if (o.xfer != nullptr)
            {
                inFlight.push_back(o.xfer.get());
            }
        }
        // Fixed, independent of requestTimeoutMs: a dead peer's write never completes, so waiting
        // longer buys nothing; on a live link a default 32 MiB chunk lands well within 5 s; and a tiny
        // request_timeout_ms must not shorten a legitimate in-flight write.
        constexpr int kShutdownWriteDrainMs = 5000;
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kShutdownWriteDrainMs);
        while (!inFlight.empty())
        {
            inFlight.erase(std::remove_if(inFlight.begin(), inFlight.end(),
                               [](TransferStatus* x) { return x->wait(0) != TransferState::kIN_PROGRESS; }),
                inFlight.end());
            if (inFlight.empty() || std::chrono::steady_clock::now() >= deadline)
            {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!inFlight.empty())
        {
            TLLM_LOG_WARNING(
                "BounceTransport(%s): %zu outbound writes still in flight at shutdown; arena teardown may race the NIC",
                mCtx.selfName.c_str(), inFlight.size());
        }
    }
    std::vector<std::unique_ptr<TransferStatus>> releaseRetry;
    for (auto& [rid, req] : mRequests)
    {
        for (auto& p : req.posted)
        {
            bounceRangeEnd(p.nvtxGather);
            bounceRangeEnd(p.nvtxWrite);
            bounceRangeEnd(p.nvtxAckWait);
            if (p.state == PostState::Writing && p.xfer != nullptr)
            {
                if (!p.xfer->release())
                {
                    releaseRetry.push_back(std::move(p.xfer));
                }
            }
            if (p.ctx != nullptr)
            {
                mCtx.exec->release(p.ctx); // still-gathering chunk: return its borrowed exec context
                p.ctx = nullptr;
            }
        }
        bounceRangeEnd(req.nvtxGrantWait);
        bounceRangeEnd(req.nvtxCreditStarved);
        bounceRangeEnd(req.nvtxArenaStarved);
        bounceRangeEnd(req.nvtxReq);
        try
        {
            req.promise->set_value({TransferState::kFAILURE, BounceFailReason::kShutdown});
        }
        catch (...)
        {
            // set_value throws std::future_error ONLY if the promise is already satisfied — a benign
            // double-resolve (a request resolves exactly once); intentionally ignored, not a failure.
        }
    }
    mRequests.clear();
    // Release the handles of deferred writes (waited on above) without recycling their regions or
    // sending deferred control messages: no producer remains, and shutdown must not grant work
    // against an arena being torn down.
    for (auto& o : mOrphanLocal)
    {
        if (o.xfer != nullptr && !o.xfer->release())
        {
            releaseRetry.push_back(std::move(o.xfer));
        }
    }
    mOrphanLocal.clear();
    // Parked gathers: the caller's cudaDeviceSynchronize already drained every stream, so return the
    // exec contexts unconditionally. Their regions are left to arena destruction like every other
    // chunk's: the ring is torn down and grants are discarded, so recycling would be pointless.
    for (auto const& o : mOrphanGather)
    {
        mCtx.exec->release(o.ctx);
    }
    mOrphanGather.clear();
    // Retry failed releases once after all producers/futures have been stopped. A persistent
    // backend failure gets a final bounded attempt from the status object's destructor.
    for (auto& status : releaseRetry)
    {
        if (!status->release())
        {
            TLLM_LOG_WARNING(
                "BounceTransport(%s): NIXL handle still retained after shutdown retry", mCtx.selfName.c_str());
        }
    }
    // Deferred cancels aren't sent at shutdown: in-flight RDMA writes aren't drained by the device
    // sync (they're NIXL, not CUDA-stream), so a cancel could still race a write. The receiver
    // reclaims those regions via its own teardown / peer-loss path.
    mPendingCancel.clear();
    for (auto& [rid, pending] : mAwaitingDrain)
    {
        if (auto drain = pending.drain.lock())
        {
            drain->completion.set_value(false);
        }
    }
    mAwaitingDrain.clear();
}

// ============================================================================
// BounceTransport — the reactor
// ============================================================================

BounceTransport::BounceTransport(std::string selfName, BounceConfig cfg, int deviceId, ControlChannel* channel,
    NixlTransferAgent& agent, BounceArena* arena, ExecPool* exec)
    : mCtx(std::move(selfName), cfg, deviceId, channel, agent, arena, exec)
    , mReceiver(mCtx)
    , mSender(mCtx)
{
    // A bounce chunk must fit a fully-drained arena, or its GRANT can never succeed and the flow
    // stalls until requestTimeoutMs. The buddy allocator rounds usable capacity down and each allocation up
    // to a power of two, so comparing maxChunkSizeBytes directly with arenaSizeBytes is insufficient
    // (e.g. a 96 MiB arena has only 64 MiB usable, so a 65 MiB chunk never fits). Clamp to the largest
    // block the drained arena can actually hand out.
    std::size_t const cap = mCtx.scheduler.arenaCapacity();
    if (cap < mCtx.cfg.arenaSizeBytes)
    {
        // The whole arena is allocated and NIXL-registered, but only the power-of-two prefix is
        // ever handed out (e.g. 384 MiB -> 256 MiB usable).
        // KiB so sub-MiB (test) arenas do not read as "0 MiB".
        TLLM_LOG_WARNING(
            "BounceTransport(%s): bounce arena of %zu KiB has only %zu KiB usable (%zu KiB stranded); the buddy "
            "allocator rounds capacity down to a power of two -> set kv_cache_bounce_size_mb to a power of two",
            mCtx.selfName.c_str(), mCtx.cfg.arenaSizeBytes >> 10, cap >> 10, (mCtx.cfg.arenaSizeBytes - cap) >> 10);
    }
    if (mCtx.cfg.maxChunkSizeBytes > cap)
    {
        TLLM_LOG_WARNING(
            "BounceTransport(%s): maxChunkSizeBytes=%zu exceeds usable arena capacity=%zu; clamping to %zu",
            mCtx.selfName.c_str(), static_cast<std::size_t>(mCtx.cfg.maxChunkSizeBytes), cap, cap);
        mCtx.cfg.maxChunkSizeBytes = cap;
    }
    try
    {
        mReceiver.startWorkers();
        mIoThread = std::thread(&BounceTransport::ioLoop, this);
    }
    catch (...)
    {
        // Thread creation failed partway (resource exhaustion). The destructor won't run — the
        // constructor is throwing — so join any scatter workers already spawned here, or their
        // std::thread destructors call std::terminate.
        mCtx.stop.store(true, std::memory_order_release);
        mReceiver.wake();
        mReceiver.joinWorkers();
        throw;
    }
}

BounceTransport::~BounceTransport()
{
    shutdown();
}

void BounceTransport::shutdown()
{
    bool expected = false;
    if (!mCtx.stop.compare_exchange_strong(expected, true))
    {
        return;       // already shut down
    }
    mReceiver.wake(); // wake scatter workers so they observe stop
    if (mIoThread.joinable())
    {
        mIoThread.join();
    }
    mReceiver.joinWorkers();
    // Threads are joined, but in-flight gather/scatter kernels may still be queued on ExecPool
    // streams referencing the arena. Drain the device BEFORE we release contexts and let the caller
    // tear down ExecPool/BounceArena — otherwise ~ExecPool's cudaStreamDestroy + ~BounceArena's
    // cudaFree could race a kernel still reading the arena. (Teardown-only; a full-device sync is
    // acceptable here.) Warn-only (we're in teardown / a dtor path -> must not throw); the user
    // should still see a GPU fault. shutdown() may run on a thread whose current device isn't ours.
    TLLM_CUDA_CHECK_WARN(cudaSetDevice(mCtx.deviceId));
    TLLM_CUDA_CHECK_WARN(cudaDeviceSynchronize());
    mSender.failAll();
}

std::string BounceTransport::localHandshakeBlob() const
{
    auto endpoint = mCtx.localEndpoint();
    if (endpoint.empty())
    {
        TLLM_THROW("BounceTransport(%s): ZMQ control requires a non-empty local endpoint", mCtx.selfName.c_str());
    }
    BounceHandshake handshake;
    handshake.wireVersion = kBounceVersion;
    handshake.controlKind = BounceControlKind::kZMQ;
    handshake.arenaUsableCapacityBytes = mCtx.scheduler.arenaCapacity();
    handshake.maxChunkSizeBytes = mCtx.cfg.maxChunkSizeBytes; // post-ctor-clamp effective value
    handshake.requestTimeoutMs = mCtx.cfg.requestTimeoutMs;
    handshake.receiveToken = mReceiveToken;
    handshake.endpoint = std::move(endpoint);
    return encodeHandshake(handshake);
}

std::optional<BounceHandshake> BounceTransport::compatibleHandshake(
    std::string const& peer, std::string const& blob) const
{
    if (blob.empty())
    {
        TLLM_LOG_WARNING(
            "BounceTransport(%s): peer %s does not advertise bounce, so this agent uses standard NIXL for it and "
            "its bounce arena stays idle for that peer. Possible causes on the peer: kv_cache_bounce_size_mb is 0, "
            "the build has no bounce support (libzmq), or bounce init failed",
            mCtx.selfName.c_str(), peer.c_str());
        return std::nullopt;
    }

    BounceHandshake handshake;
    if (!decodeHandshake(blob, handshake))
    {
        TLLM_LOG_WARNING(
            "BounceTransport(%s): peer %s advertised a bounce handshake this build cannot read (another release, or "
            "corrupt) -> bounce disabled for "
            "this peer (NIXL fallback)",
            mCtx.selfName.c_str(), peer.c_str());
        return std::nullopt;
    }
    auto const localControlKind = BounceControlKind::kZMQ;
    // STRICT equality. maxChunkSizeBytes is compared on the effective (post-clamp) values both
    // sides advertise; each side already clamped its own value to its usable arena capacity, so
    // equality also guarantees our chunks always fit the peer's arena and its scatter scratch
    // (sized for its own maxChunkSizeBytes). requestTimeoutMs must match because the receiver's
    // lease (2x ITS value) must exceed the SENDER's timeout; the quarantine (1x) starts at lease expiry
    // or at a receiver-side peer teardown (forgetPeer via reclaimByPrefix) and on the lease path needs
    // no extra margin (see BounceConfig::deriveDependentTimeouts). Local-only knobs
    // (worker/stream counts, the
    // zero-copy-argument path, granularity, arena size) intentionally do NOT have to match.
    if (handshake.wireVersion != kBounceVersion || handshake.controlKind != localControlKind
        || handshake.maxChunkSizeBytes != mCtx.cfg.maxChunkSizeBytes
        || handshake.requestTimeoutMs != mCtx.cfg.requestTimeoutMs)
    {
        // The chunk cap is clamped to each side's usable arena capacity; both capacities are printed so
        // an arena-induced mismatch is visible without a separate hint.
        TLLM_LOG_WARNING(
            "BounceTransport(%s): peer %s bounce handshake incompatible (wireVersion %u vs %u, controlKind "
            "%u vs %u, maxChunkSizeBytes %llu vs %zu, requestTimeoutMs %d vs %d, peer arenaUsableCapacityBytes "
            "%llu vs %zu) -> bounce disabled for this peer (NIXL fallback)",
            mCtx.selfName.c_str(), peer.c_str(), static_cast<unsigned>(handshake.wireVersion),
            static_cast<unsigned>(kBounceVersion), static_cast<unsigned>(handshake.controlKind),
            static_cast<unsigned>(localControlKind), static_cast<unsigned long long>(handshake.maxChunkSizeBytes),
            static_cast<std::size_t>(mCtx.cfg.maxChunkSizeBytes), handshake.requestTimeoutMs, mCtx.cfg.requestTimeoutMs,
            static_cast<unsigned long long>(handshake.arenaUsableCapacityBytes), mCtx.scheduler.arenaCapacity());
        return std::nullopt;
    }
    if (handshake.endpoint.empty())
    {
        TLLM_LOG_WARNING(
            "BounceTransport(%s): peer %s advertised an empty bounce endpoint -> bounce disabled for this "
            "peer (NIXL fallback)",
            mCtx.selfName.c_str(), peer.c_str());
        return std::nullopt;
    }
    return handshake;
}

bool BounceTransport::registerPeerHandshake(std::string const& peer, std::string const& blob)
{
    auto const handshake = compatibleHandshake(peer, blob);
    if (!handshake)
    {
        mCtx.unregisterPeer(peer);
        return false;
    }
    try
    {
        if (mCtx.registerPeer(peer, handshake->endpoint, handshake->receiveToken))
        {
            return true;
        }
        TLLM_LOG_WARNING(
            "BounceTransport(%s): peer %s bounce endpoint could not be registered -> bounce disabled for "
            "this peer (NIXL fallback)",
            mCtx.selfName.c_str(), peer.c_str());
    }
    catch (std::exception const& e)
    {
        // Peer input must never throw out of the metadata-exchange path (loadRemoteAgent).
        TLLM_LOG_WARNING(
            "BounceTransport(%s): peer %s bounce endpoint '%s' rejected: %s -> bounce disabled for "
            "this peer (NIXL fallback)",
            mCtx.selfName.c_str(), peer.c_str(), handshake->endpoint.c_str(), e.what());
    }
    return false;
}

bool BounceTransport::hasPeerHandshake(std::string const& peer) const
{
    return mCtx.registeredReceiveToken(peer).has_value();
}

void BounceTransport::forgetPeer(std::string const& peer)
{
    // Drop the registration and the control-channel DEALER to this peer SYNCHRONOUSLY here. Doing it
    // on the caller thread — rather than on the IO thread in drainForgets — gives a deterministic
    // happens-before for any registration the caller issues after forgetPeer() returns (e.g.
    // re-establishing a peer that came back): the dealer is already gone, so that registration
    // rebuilds it instead of racing an async removal that would otherwise erase the fresh dealer.
    // From here on nothing carrying the peer's receive token is sent (even over a route a later WANT
    // bootstraps) until a fresh loadRemoteAgent re-validates its handshake; the in-flight requests
    // degrade to a FAILURE — never corruption.
    mCtx.unregisterPeer(peer);
    // The scheduler / request-table reclaim still runs on the IO thread (drainForgets) so that state
    // stays owned by a single thread. Safe to call from invalidateRemoteAgent.
    std::lock_guard<std::mutex> lk(mForgetMu);
    mForgetPeers.push_back(peer);
}

void BounceTransport::drainForgets()
{
    std::vector<std::string> peers;
    {
        std::lock_guard<std::mutex> lk(mForgetMu);
        if (mForgetPeers.empty())
        {
            return;
        }
        peers.swap(mForgetPeers);
    }
    for (auto const& peer : peers)
    {
        mReceiver.forget(peer); // reclaim receiver-side credits/jobs of the gone peer
        mSender.forget(peer);   // fail in-flight sender requests to the gone peer
        // NOTE: the control-channel DEALER for this peer was already dropped synchronously in
        // forgetPeer() (see there); we only reclaim scheduler/request state on this (IO) thread.
    }
}

void BounceTransport::ioLoop()
{
    bounceNameThread("bounceIO");
    // Pin this thread to our device up front; if it fails, every CUDA op in the loop targets the wrong
    // device (the transport is effectively broken). Can't throw out of a thread fn -> warn-only.
    TLLM_CUDA_CHECK_WARN(cudaSetDevice(mCtx.deviceId));
    std::string peer;
    std::string blob;
    while (!mCtx.stop.load(std::memory_order_acquire))
    {
        // Exception boundary: this is a thread entry, so anything escaping here would
        // std::terminate the process. recv() can throw zmq::error_t (e.g. EINTR/ETERM from
        // zmq_poll) and the handlers may throw on peer input; log, back off briefly (so a
        // persistent error can't hot-spin the core), and keep serving — in-flight requests still
        // resolve via checkTimeouts, never a hang (R5).
        try
        {
            tick(peer, blob);
        }
        catch (std::exception const& e)
        {
            TLLM_LOG_WARNING("BounceTransport(%s): IO tick failed: %s", mCtx.selfName.c_str(), e.what());
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}

void BounceTransport::tick(std::string& peer, std::string& blob)
{
    // Adaptive poll wait. When there is GPU/RDMA work to poll — gather/write in flight on the
    // sender (localHeldCount>0) or scatter in flight on the receiver (mScattering) — use a 0ms
    // timeout so cudaEventQuery / getXferStatus / scatter completions are detected ASAP (low
    // latency on the critical path; also keeps UCX progress driven). When fully idle (only
    // waiting on a control message), sleep up to 1ms so the IO thread doesn't busy-spin a core.
    // A request merely waiting for a GRANT (nothing posted yet) is NOT "busy", so a stalled /
    // unreachable peer won't spin a core until requestTimeoutMs. Both checks are IO-thread-only.
    bool const busy = mSender.busy() || mReceiver.busy();
    int const timeoutMs = busy ? 0 : 1;
    bool work = false;
    if (mCtx.receive(peer, blob, timeoutMs))
    {
        dispatch(peer, blob);
        work = true;
    }
    work |= mSender.drainGatherReady(); // post writes for chunks whose gather kernel just finished
    work |= mSender.pollSenderHandles();
    work |= mReceiver.drainScatterDone();
    work |= mSender.drainOrphanLocal();  // recycle failed-but-in-flight write regions once their write ends
    work |= mSender.drainOrphanGather(); // recycle failed-but-still-gathering regions once their exec stream is idle
    drainForgets();
    mSender.drainPendingPosts();         // retry credits parked when the arena was full (onAck freed regions)
    mSender.checkTimeouts();
    mReceiver.checkTimeouts();           // expire grant leases of silent senders + free post-quarantine regions
    // Idle backoff: when there IS in-flight work (busy → 0ms poll) but nothing actually advanced
    // this pass — the classic case being a gather stalled behind unrelated model kernels (gather
    // event stays NotReady) — keep latency low for the first few spins, then sleep briefly so we
    // don't peg a core at 100%. Any control message or forward progress resets the counter.
    if (work)
    {
        mIdleSpins = 0;
    }
    else if (busy)
    {
        constexpr std::uint32_t kSpinBeforeBackoff = 64;
        if (mIdleSpins < kSpinBeforeBackoff)
        {
            ++mIdleSpins;
        }
        else
        {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

void BounceTransport::dispatch(std::string const& peer, std::string const& blob)
{
    BounceMsgHeader h{};
    if (!decodeHeader(blob, h))
    {
        return;
    }
    auto const type = static_cast<BounceMsgType>(h.msgType);
    bool const toReceiver = type == BounceMsgType::kWANT || type == BounceMsgType::kDATA;
    if (toReceiver && h.receiveToken != mReceiveToken)
    {
        mCtx.warnUnauthorized(type, "the receive token is not this agent's");
        return;
    }
    switch (type)
    {
    case BounceMsgType::kWANT: mReceiver.onWant(peer, h, blob); break;  // [R]
    case BounceMsgType::kGRANT: mSender.onGrant(peer, h, blob); break;  // [S]
    case BounceMsgType::kDATA: mReceiver.onData(peer, h, blob); break;  // [R]
    case BounceMsgType::kACK: mSender.onAck(peer, h); break;            // [S]
    case BounceMsgType::kNACK: mSender.onNack(peer, h); break;          // [S]
    case BounceMsgType::kDRAIN_ACK: mSender.onDrainAck(peer, h); break; // [S]
    default: break;
    }
}

} // namespace tensorrt_llm::executor::kv_cache::bounce
