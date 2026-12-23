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

#include "kv_cache_manager_v2/utils/hostMemBacking.h"
#include "kv_cache_manager_v2/exceptions.h"
#include "kv_cache_manager_v2/utils/hostMem.h"
#include "kv_cache_manager_v2/utils/math.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/runtime/moeLoadBalancer/topologyDetector.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <cuda.h>
#include <fstream>
#include <map>
#include <numaif.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

namespace
{

//! Minimum granularity madvise accepts. The fill worker commits in much larger
//! chunks; this is only the alignment floor.
//!
//! Aligning further, to the huge page size, is deliberately not done: populating
//! a sub-range of a MADV_HUGEPAGE mapping keeps the pages huge and does not
//! split the VMA, so a chunk edge inside a huge page costs nothing.
size_t commitAlignment()
{
    return static_cast<size_t>(::sysconf(_SC_PAGESIZE));
}

} // namespace

size_t hostMemSizeGranularity() noexcept
{
    // A page is the only hard bound; 2 MiB is the floor because that is the huge page the
    // backing asks for, and a size quantized below it would straddle one for no gain.
    static size_t const unit = std::max(size_t{2} << 20, commitAlignment());
    return unit;
}

namespace
{

//! Bytes one step populates. Large enough that the call overhead disappears against the
//! faulting, small enough that a caller publishing progress between steps releases an
//! early waiter early.
constexpr size_t kCommitChunkSize = 32ULL << 20;

//! Bytes one registration covers, before the register unit rounds it down. Near the commit
//! chunk so the two advance together, and small enough that the tail a shrink has to split
//! is cheap to put back.
constexpr size_t kRegisterChunkTarget = 32ULL << 20;

//! The pages [addr, addr + size) touches, widened to whole pages.
//!
//! For calls that must cover at least the range: populating or opening a few
//! bytes either side is harmless, and a unit may start or end mid-page because
//! units are sized in slots rather than pages.
std::pair<MemAddress, size_t> pagesCovering(MemAddress addr, size_t size)
{
    size_t const page = commitAlignment();
    MemAddress const begin = addr & ~static_cast<MemAddress>(page - 1);
    MemAddress const end = roundUp(addr + size, page);
    return {begin, static_cast<size_t>(end - begin)};
}

//! The pages wholly inside [addr, addr + size).
//!
//! For calls that must not reach past the range: a page shared with the
//! neighbouring unit is left alone, because discarding or protecting it would
//! take bytes that still belong to that unit. At most one page per boundary
//! stays resident, which is the price of not corrupting the neighbour.
std::pair<MemAddress, size_t> pagesWithin(MemAddress addr, size_t size)
{
    size_t const page = commitAlignment();
    MemAddress const begin = roundUp(addr, page);
    MemAddress const end = (addr + size) & ~static_cast<MemAddress>(page - 1);
    return {begin, end > begin ? static_cast<size_t>(end - begin) : 0};
}

//! Whether the host has more than one NUMA node, read from sysfs because libnuma may be unusable.
bool hostHasMultipleNumaNodes()
{
    std::ifstream online("/sys/devices/system/node/online");
    std::string nodes;
    // One node reads as its number, several as a range or list such as "0-1" or "0,2".
    return static_cast<bool>(online >> nodes) && nodes.find_first_of(",-") != std::string::npos;
}

//! Places the pages of [addr, addr + size) on `numaNode`, or on the NUMA node
//! the current GPU attaches to when it is unset.
//!
//! The policy is attached to the address range, not to a thread, so it holds
//! whichever thread happens to fault a page in. Setting it on the whole range
//! before anything is committed also avoids splitting the mapping, which a
//! per-chunk policy would do.
//!
//! Best effort, with a working fallback rather than no placement at all. Where
//! mbind cannot be applied -- no libnuma, a single node, a GPU that reports no
//! affinity, or a container whose seccomp profile rejects the call -- the range
//! keeps MPOL_DEFAULT, which faults each page onto the node of the CPU that
//! first touches it. The fill worker binds itself to the GPU's node before
//! committing, and it is the thread that first touches every page, so the
//! common path still places correctly without mbind.
//!
//! What mbind adds is independence from *which* thread faults a page: a reader
//! that races past the watermark, or a re-fault after decommit, need not be the
//! bound worker. That is why the policy is attached to the range even though
//! first touch would usually suffice.
//!
//! The fallback is not equivalent for allowRemoteFallback == false. First touch
//! prefers the local node and silently takes a remote page when that node
//! cannot satisfy it, which is MPOL_PREFERRED's behaviour. Only MPOL_BIND
//! refuses, and nothing unprivileged reproduces that -- set_mempolicy is gated
//! with mbind. So on a multi-node host a strict request fails wherever mbind
//! cannot be applied, rather than degrading to a preference.
//!
//! Note for containers: mbind, set_mempolicy and get_mempolicy sit behind
//! CAP_SYS_NICE in Docker's default seccomp profile, so an unprivileged
//! container falls back to first touch.
void bindRangeToNumaNode(MemAddress addr, size_t size, std::optional<int> numaNode, bool allowRemoteFallback)
{
    bool const available = numa_available() >= 0;
    int const maxNode = available ? numa_max_node() : -1;
    int const gpuNode
        = (available && maxNode >= 1) ? runtime::TopologyDetector::getInstance().getCurrentGpuNumaId() : -1;
    detail::bindRangeToNumaNode(addr, size, numaNode, allowRemoteFallback, gpuNode,
        available ? false : hostHasMultipleNumaNodes(), available, maxNode);
}

} // namespace

namespace detail
{

NumaPolicyOutcome bindRangeToNumaNode(MemAddress addr, size_t size, std::optional<int> numaNode,
    bool allowRemoteFallback, int gpuNode, bool hasMultipleNumaNodes, bool libnumaAvailable, int maxNode,
    MbindFn mbindFn)
{
    if (!libnumaAvailable)
    {
        if (!allowRemoteFallback && hasMultipleNumaNodes)
        {
            throw LogicError(
                "KVCM2 host tier: a strict NUMA binding needs the NUMA system calls, which libnuma reports "
                "unavailable (in a container, the seccomp profile may block them); allow a remote fallback "
                "(allow_remote_numa_fallback=true, kv_cache_config.host_cache_bind_to_gpu_numa_node=false) to accept "
                "first-touch placement.");
        }
        return NumaPolicyOutcome::kSkipped;
    }
    if (maxNode < 1)
    {
        return NumaPolicyOutcome::kSkipped;
    }
    int const node = numaNode.value_or(gpuNode);
    if (node < 0)
    {
        if (!allowRemoteFallback)
        {
            throw LogicError(
                "KVCM2 host tier: a strict NUMA binding needs a node, but the GPU reports none; name one "
                "(numa_node) or allow a remote fallback (allow_remote_numa_fallback=true).");
        }
        TLLM_LOG_WARNING("KVCM2 host tier: GPU reports no NUMA node; leaving page placement to first touch");
        return NumaPolicyOutcome::kSkipped;
    }

    // MPOL_BIND fails an allocation the node cannot satisfy; MPOL_PREFERRED
    // takes a remote page instead, trading bandwidth for capacity.
    int const mode = allowRemoteFallback ? MPOL_PREFERRED : MPOL_BIND;
    long mbindResult = 0;
    int error = 0;
    if (node > maxNode)
    {
        mbindResult = -1;
        error = EINVAL;
    }
    else if (mbindFn != nullptr)
    {
        constexpr size_t kBitsPerWord = sizeof(unsigned long) * 8;
        size_t const maxBit = static_cast<size_t>(maxNode);
        std::vector<unsigned long> rawMask((maxBit / kBitsPerWord) + 1, 0UL);
        rawMask[static_cast<size_t>(node) / kBitsPerWord] |= 1UL << (static_cast<size_t>(node) % kBitsPerWord);
        errno = 0;
        mbindResult
            = mbindFn(reinterpret_cast<void*>(addr), size, mode, rawMask.data(), rawMask.size() * kBitsPerWord + 1, 0);
        error = errno;
    }
    else
    {
        std::unique_ptr<bitmask, decltype(&numa_free_nodemask)> mask{numa_allocate_nodemask(), &numa_free_nodemask};
        if (mask == nullptr)
        {
            if (!allowRemoteFallback)
            {
                throw LogicError("KVCM2 host tier: failed to allocate libnuma nodemask for strict binding to NUMA node "
                    + std::to_string(node) + ".");
            }
            return NumaPolicyOutcome::kSkipped;
        }
        if (static_cast<unsigned long>(node) >= mask->size)
        {
            mbindResult = -1;
            error = EINVAL;
        }
        else
        {
            numa_bitmask_setbit(mask.get(), static_cast<unsigned>(node));
            mbindResult = ::mbind(reinterpret_cast<void*>(addr), size, mode, mask->maskp, mask->size + 1, 0);
            error = errno;
        }
    }

    if (mbindResult != 0)
    {
        if (!allowRemoteFallback)
        {
            // First touch prefers the local node but takes a remote page rather
            // than failing, so it cannot stand in for a strict binding. Refusing
            // here is better than running as though the request was honoured.
            throw LogicError("KVCM2 host tier: a strict binding to NUMA node " + std::to_string(node)
                + " requires mbind, which failed with errno " + std::to_string(error)
                + ". In a container this usually means CAP_SYS_NICE is absent; grant it, or allow a remote "
                  "fallback (allow_remote_numa_fallback=true, kv_cache_config.host_cache_bind_to_gpu_numa_node="
                  "false) to accept first-touch placement.");
        }
        char const* const hint
            = (error == EPERM || error == ENOSYS) ? " (in a container this usually means CAP_SYS_NICE is absent)" : "";
        if (node == gpuNode)
        {
            TLLM_LOG_WARNING(
                "KVCM2 host tier: mbind to NUMA node %d failed with errno %d; falling back to first-touch placement "
                "by the fill worker, which is bound to that node%s. Placement is preserved; no behaviour is lost here.",
                node, error, hint);
        }
        else if (gpuNode >= 0)
        {
            TLLM_LOG_WARNING(
                "KVCM2 host tier: mbind to NUMA node %d failed with errno %d; pages fall to first-touch placement by "
                "the fill worker, which is bound to the GPU's NUMA node %d instead%s.",
                node, error, gpuNode, hint);
        }
        else
        {
            TLLM_LOG_WARNING(
                "KVCM2 host tier: mbind to NUMA node %d failed with errno %d; pages fall to first-touch placement%s.",
                node, error, hint);
        }
        return NumaPolicyOutcome::kFallbackFirstTouch;
    }
    TLLM_LOG_INFO("KVCM2 host tier: pages bound to NUMA node %d (%s)", node,
        allowRemoteFallback ? "remote fallback allowed" : "strict");
    return NumaPolicyOutcome::kBound;
}

} // namespace detail

HostMemBacking::HostMemBacking(size_t vmSize, HostMemBackingOptions const& options)
    : mUnit(hostMemSizeGranularity())
    , mRegUnit(std::max<size_t>(options.registerUnit, 1))
    // Whole register units, so no bound falls inside one.
    , mRegChunk(std::max(kRegisterChunkTarget / mRegUnit * mRegUnit, mRegUnit))
    , mAllowRemoteNumaFallback(options.allowRemoteNumaFallback)
{
    if (vmSize == 0)
    {
        return;
    }
    // The caller rounds: a reservation silently made larger is one the caller does not
    // know it can resize into.
    TLLM_CHECK_WITH_INFO(
        vmSize % mUnit == 0, "HostMemBacking reservation %zu is not a multiple of the granularity %zu", vmSize, mUnit);

    cuCheck(cuCtxGetCurrent(reinterpret_cast<CUcontext*>(&mContext)));
    TLLM_CHECK_WITH_INFO(mContext != nullptr, "HostMemBacking needs a current CUDA context");

    // No alignment is asked of the mapping: registration needs none, and the
    // madvise and mprotect calls round to pages themselves. The mapped length is
    // page-rounded so the guard below covers whole pages.
    mMapped = roundUp(vmSize, commitAlignment());
    mAddr = hostMmap(mMapped);
    mSize = vmSize;

    //! Applied once over the whole mapping. Per-chunk page-mode advice would
    //! change VMA flags and split the mapping into one VMA per chunk.
    hostMadvisePageMode(mAddr, mSize, hostUseThp(options.useThp));
    bindRangeToNumaNode(mAddr, mSize, options.numaNode, mAllowRemoteNumaFallback);

    // Nothing is reachable until a step opens it, so a read that runs ahead of
    // the fill faults rather than returning zeros from an untouched page. Costs
    // one VMA and is independent of the size: with no resident pages there are
    // no page tables to rewrite.
    auto const [guardAddr, guardSize] = pagesCovering(mAddr, mSize);
    if (::mprotect(reinterpret_cast<void*>(guardAddr), guardSize, PROT_NONE) != 0)
    {
        hostMunmap(mAddr, mMapped);
        mAddr = 0;
        mSize = 0;
        mMapped = 0;
        throw HostOOMError(std::string("mprotect(PROT_NONE) failed: ") + std::strerror(errno));
    }
}

HostMemBacking::~HostMemBacking()
{
    HostMemBacking::destroy();
}

void HostMemBacking::setTargetSize(size_t size)
{
    TLLM_CHECK_WITH_INFO(mAddr != 0, "HostMemBacking::setTargetSize on a backing that reserved nothing");
    TLLM_CHECK_WITH_INFO(size <= mSize, "HostMemBacking target %zu exceeds the reservation of %zu", size, mSize);
    TLLM_CHECK_WITH_INFO(
        size % mUnit == 0, "HostMemBacking target %zu is not a multiple of the granularity %zu", size, mUnit);
    size_t const committed = mCommitted.load(std::memory_order_relaxed);
    TLLM_CHECK_WITH_INFO(committed == mTarget, "HostMemBacking: a new target with %zu of %zu bytes still to commit",
        mTarget - committed, mTarget);
    mTarget = size;
}

size_t HostMemBacking::resizeStep(bool populated)
{
    size_t const committed = mCommitted.load(std::memory_order_relaxed);
    if (committed == mTarget)
    {
        return mRegisteredEnd;
    }
    // cuMemHostRegister needs a current context; the fill worker has only set
    // the device, which does not give it one.
    cuCheck(cuCtxSetCurrent(static_cast<CUcontext>(mContext)));

    if (committed < mTarget)
    {
        // Rounding up from one past the end lands on the next chunk boundary
        // whether or not the previous step ended on one, so a step that resumed
        // a partial chunk completes it rather than carrying the offset forward.
        commitUpTo(std::min(roundUp(committed + 1, kCommitChunkSize), mTarget), populated);
    }
    else
    {
        decommitFrom(std::max(mTarget, (committed - 1) / kCommitChunkSize * kCommitChunkSize));
    }
    return mRegisteredEnd;
}

size_t HostMemBacking::commitChunkSize() noexcept
{
    return kCommitChunkSize;
}

size_t HostMemBacking::nextStepEnd() const noexcept
{
    size_t const committed = mCommitted.load(std::memory_order_relaxed);
    return committed < mTarget ? std::min(roundUp(committed + 1, kCommitChunkSize), mTarget) : committed;
}

void HostMemBacking::resizeTo(size_t size)
{
    setTargetSize(size);
    while (mCommitted.load(std::memory_order_relaxed) != mTarget)
    {
        resizeStep();
    }
}

void HostMemBacking::shrinkToDirectly(size_t size)
{
    setTargetSize(size);
    size_t const committed = mCommitted.load(std::memory_order_relaxed);
    TLLM_CHECK_WITH_INFO(
        size <= committed, "HostMemBacking::shrinkToDirectly target %zu exceeds committed %zu", size, committed);
    if (committed == mTarget)
    {
        return;
    }
    cuCheck(cuCtxSetCurrent(static_cast<CUcontext>(mContext)));
    decommitFrom(mTarget);
}

void HostMemBacking::abortGrowTo(size_t size) noexcept
{
    if (mAddr == 0)
    {
        return;
    }
    size_t const committed = mCommitted.load(std::memory_order_relaxed);
    size_t const clamped = std::min(size, committed);
    size_t const uncommittedBegin = committed;
    size_t const uncommittedSize = mTarget > uncommittedBegin ? mTarget - uncommittedBegin : 0;
    if (mContext != nullptr)
    {
        (void) cuCtxSetCurrent(static_cast<CUcontext>(mContext));
    }
    // Discard any pages opened/populated above mCommitted by an interrupted grow step before
    // decommitting completed speculative steps.
    if (uncommittedSize > 0)
    {
        discardUncommitted(uncommittedBegin, uncommittedSize);
    }
    decommitFrom(clamped);
    mTarget = mCommitted.load(std::memory_order_relaxed);
}

void HostMemBacking::commitUpTo(size_t end, bool populated)
{
    size_t const begin = mCommitted.load(std::memory_order_relaxed);
    // With `populated` the caller has already opened and populated this range;
    // the step only has to register it.
    if (!populated)
    {
        open(begin, end - begin);
        populate(begin, end - begin);
    }

    size_t const beginReg = mRegisteredEnd;
    mCommitted.store(end, std::memory_order_release);
    try
    {
        registerUpTo(end, /*allowPartialChunk=*/end == mTarget);
    }
    catch (...)
    {
        // A failed step must take nothing, so what it populated goes back. Roll back to the
        // pre-step registration boundary `beginReg` so we never call cuMemHostRegister on a
        // speculative range under OOM and poison KVCM2.
        decommitFrom(begin, beginReg);
        throw;
    }
}

void HostMemBacking::open(size_t offset, size_t size)
{
    TLLM_CHECK_DEBUG(mAddr != 0 && offset + size <= mSize);
    auto const [openAddr, openSize] = pagesCovering(mAddr + offset, size);
    if (::mprotect(reinterpret_cast<void*>(openAddr), openSize, PROT_READ | PROT_WRITE) != 0)
    {
        throw HostOOMError(std::string("mprotect(PROT_READ|PROT_WRITE) failed: ") + std::strerror(errno));
    }
}

void HostMemBacking::populate(size_t offset, size_t size) const
{
    TLLM_CHECK_DEBUG(mAddr != 0 && offset + size <= mSize);
    // Allocating and zeroing through the kernel's fault path is the point of
    // this backing: it scales across processes, where the driver serializes the
    // same work on a per-process lock.
    //
    // Each call holds the process's mmap_lock for reading throughout, and
    // whatever needs it for writing -- mprotect and registration by other
    // fills, allocations on the executor -- waits for the call to finish.
    // Short calls bound that wait.
    constexpr size_t kPopulateCall = 4ULL << 20;
    auto const [fillAddr, fillSize] = pagesCovering(mAddr + offset, size);
    for (size_t done = 0; done < fillSize; done += kPopulateCall)
    {
        hostPrefaultChunk(fillAddr + done, std::min(kPopulateCall, fillSize - done));
    }
}

void HostMemBacking::registerUpTo(size_t end, bool allowPartialChunk)
{
    size_t const target = end / mRegUnit * mRegUnit;
    while (mRegisteredEnd < target)
    {
        // Rounding up from one past the start stops at the next chunk boundary, so
        // no registration ever spans one.
        size_t const chunkEnd = std::min(roundUp(mRegisteredEnd + 1, mRegChunk), target);
        if (!allowPartialChunk && chunkEnd % mRegChunk != 0)
        {
            return;
        }
        if (mRegisteredEnd % mRegChunk != 0)
        {
            // Reserve metadata slot before pinning so recording the start cannot throw after
            // cuMemHostRegister has succeeded.
            mUnalignedRegStarts.reserve(mUnalignedRegStarts.size() + 1);
        }
        CUresult const registered = cuMemHostRegister(reinterpret_cast<void*>(mAddr + mRegisteredEnd),
            chunkEnd - mRegisteredEnd, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
        if (registered == CUDA_ERROR_OUT_OF_MEMORY)
        {
            throw HostOOMError("cuMemHostRegister failed: out of memory");
        }
        cuCheck(registered);
        recordRegistrationStart(mRegisteredEnd);
        mRegisteredEnd = chunkEnd;
    }
}

void HostMemBacking::recordRegistrationStart(size_t start)
{
    // A start on a chunk boundary is the one innermostRegistrationStart() derives,
    // so remembering it would only duplicate the arithmetic.
    if (start % mRegChunk != 0)
    {
        mUnalignedRegStarts.push_back(start);
    }
}

size_t HostMemBacking::innermostRegistrationStart() const noexcept
{
    TLLM_CHECK_DEBUG(mRegisteredEnd > 0);
    // A registration never reaches past the chunk boundary above where it began,
    // so the boundary below its last byte is where it began -- unless it began
    // off a boundary, which is the case the stack exists to record.
    size_t const onChunkBoundary = (mRegisteredEnd - 1) / mRegChunk * mRegChunk;
    return mUnalignedRegStarts.empty() ? onChunkBoundary : std::max(mUnalignedRegStarts.back(), onChunkBoundary);
}

size_t HostMemBacking::dropInnermostRegistration() noexcept
{
    size_t const start = innermostRegistrationStart();
    unregisterAt(start);
    if (!mUnalignedRegStarts.empty() && mUnalignedRegStarts.back() == start)
    {
        mUnalignedRegStarts.pop_back();
    }
    // Registrations are contiguous, so the one below ends where this began.
    mRegisteredEnd = start;
    return start;
}

void HostMemBacking::unregisterAt(size_t offset) noexcept
{
    CUresult const result = cuMemHostUnregister(reinterpret_cast<void*>(mAddr + offset));
    if (result != CUDA_SUCCESS)
    {
        char const* name = nullptr;
        cuGetErrorName(result, &name);
        // The driver and this object disagree about what is registered, which the
        // pages are about to be freed on the assumption of.
        Poison::set("HostMemBacking::unregisterAt", name != nullptr ? name : "cuMemHostUnregister failed");
    }
}

size_t HostMemBacking::nextRegistrationBoundary(size_t target) const noexcept
{
    if (target >= mRegisteredEnd)
    {
        return target;
    }
    // Walk registrations downward from mRegisteredEnd using the exact same boundary rules as
    // unregisterFrom() without allocating or mutating state.
    size_t regEnd = mRegisteredEnd;
    size_t unalignedIdx = mUnalignedRegStarts.size();
    while (regEnd > target)
    {
        size_t const onChunkBoundary = (regEnd - 1) / mRegChunk * mRegChunk;
        size_t const start
            = unalignedIdx == 0 ? onChunkBoundary : std::max(mUnalignedRegStarts[unalignedIdx - 1], onChunkBoundary);
        if (unalignedIdx > 0 && mUnalignedRegStarts[unalignedIdx - 1] == start)
        {
            --unalignedIdx;
        }
        if (start < target)
        {
            // This registration spans `target`: shrinking to `target` would have to unregister
            // [start, regEnd) and re-register [start, target). Retaining up to `regEnd` drops
            // only whole registrations above it and keeps [start, regEnd) intact.
            return regEnd;
        }
        regEnd = start;
    }
    return target;
}

void HostMemBacking::unregisterFrom(size_t end) noexcept
{
    size_t const target = end / mRegUnit * mRegUnit;
    while (mRegisteredEnd > target)
    {
        size_t const start = dropInnermostRegistration();
        if (start >= target)
        {
            continue;
        }
        // That one straddled `target`. A registration cannot be shortened, so it
        // had to go whole and its surviving prefix is registered again. Leaving
        // it would pin pages madvise is about to discard.
        CUresult const result = cuMemHostRegister(reinterpret_cast<void*>(mAddr + start), target - start,
            CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
        if (result != CUDA_SUCCESS)
        {
            char const* name = nullptr;
            cuGetErrorName(result, &name);
            // The prefix stays committed but unregistered, so a copy over it would
            // fail rather than read the wrong pages. Nothing can repair that here.
            Poison::set("HostMemBacking::unregisterFrom", name != nullptr ? name : "cuMemHostRegister failed");
            return;
        }
        recordRegistrationStart(start);
        mRegisteredEnd = target;
        return;
    }
}

void HostMemBacking::decommitFrom(size_t end, std::optional<size_t> exactRegEnd) noexcept
{
    size_t const committed = mCommitted.load(std::memory_order_relaxed);
    if (mAddr == 0 || end >= committed)
    {
        return;
    }
    // Order matters and nothing enforces it: registration does not hold the
    // pages, so discarding them first destroys memory the GPU still has
    // registered, with every call reporting success.
    if (exactRegEnd.has_value())
    {
        // Drop only whole registrations strictly above *exactRegEnd (never re-registering).
        while (mRegisteredEnd > *exactRegEnd)
        {
            dropInnermostRegistration();
        }
    }
    else
    {
        unregisterFrom(end);
    }
    auto const [dropAddr, dropSize] = pagesWithin(mAddr + end, committed - end);
    mCommitted.store(end, std::memory_order_release);
    if (dropSize == 0)
    {
        return;
    }
    //! MADV_DONTNEED drops the pages without changing VMA flags, so unlike
    //! mprotect it does not split the mapping.
    if (::madvise(reinterpret_cast<void*>(dropAddr), dropSize, MADV_DONTNEED) != 0)
    {
        TLLM_LOG_WARNING("KVCM2 host tier: madvise(MADV_DONTNEED) failed with errno %d", errno);
    }
    // Back to unreachable, so a reader that outlives the shrink faults instead
    // of silently re-faulting a zero page.
    if (::mprotect(reinterpret_cast<void*>(dropAddr), dropSize, PROT_NONE) != 0)
    {
        TLLM_LOG_WARNING("KVCM2 host tier: mprotect(PROT_NONE) failed with errno %d", errno);
    }
}

void HostMemBacking::discardUncommitted(size_t offset, size_t size) noexcept
{
    if (mAddr == 0 || size == 0)
    {
        return;
    }
    // Never registered -- registration happens in the commit -- so unlike
    // decommitFrom() this only has pages to drop.
    TLLM_CHECK_DEBUG(offset >= mCommitted.load(std::memory_order_relaxed));
    auto const [dropAddr, dropSize] = pagesWithin(mAddr + offset, size);
    if (dropSize == 0)
    {
        return;
    }
    if (::madvise(reinterpret_cast<void*>(dropAddr), dropSize, MADV_DONTNEED) != 0)
    {
        TLLM_LOG_WARNING("KVCM2 host tier: madvise(MADV_DONTNEED) failed with errno %d", errno);
    }
    // Back to unreachable, undoing the open() that let it be populated.
    if (::mprotect(reinterpret_cast<void*>(dropAddr), dropSize, PROT_NONE) != 0)
    {
        TLLM_LOG_WARNING("KVCM2 host tier: mprotect(PROT_NONE) failed with errno %d", errno);
    }
}

void HostMemBacking::destroy() noexcept
{
    if (mAddr == 0)
    {
        return;
    }
    // Skipped once KVCM2 is poisoned: teardown then also skips the waits that
    // let this range's CUDA consumers finish, and unmapping under one corrupts
    // whatever is mapped there next. The range is kept instead, which costs a
    // tier in a process whose cache is already permanently unusable.
    KVCM2_POISON_ON_EXCEPT(
        [&]
        {
            unregisterFrom(0);
            hostMunmap(mAddr, mMapped);
        });
    mUnalignedRegStarts = {};
    mRegisteredEnd = 0;
    mAddr = 0;
    mSize = 0;
    mMapped = 0;
    mTarget = 0;
    mCommitted.store(0, std::memory_order_release);
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
