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

#include "coldPageCodec.h"
#include "kv_cache_manager_v2/common.h"

#include <cuda.h>

#include "tensorrt_llm/common/assert.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

//! Direction of a host<->device page copy. The two directions need different optimization:
//! reads from host needs stronger latency hiding.
enum class CopyDirection : std::uint8_t
{
    //! device -> pinned host (KV cache offload / eviction).
    kD2H,
    //! pinned host -> device (KV cache onboard / recall).
    kH2D,
};

//! One pool's worth of work: a single source/destination base pointer pair plus a device-resident
//! list of (dst, src) page indices. Page size is uniform within a pool.
struct PoolCopyArgs
{
    //! Base of the destination pool/blob. Must be 16-byte aligned.
    CUdeviceptr dstBase = 0;
    //! Base of the source pool/blob. Must be 16-byte aligned.
    CUdeviceptr srcBase = 0;
    //! Bytes between consecutive destination pages. Must be a multiple of 16.
    uint64_t dstStride = 0;
    //! Bytes between consecutive source pages. Must be a multiple of 16.
    uint64_t srcStride = 0;
    //! Bytes copied per page. Must be a multiple of 16.
    uint32_t bytesPerPage = 0;
    //! Array of `numPairs` index pairs. It must reside in the memory space reported by
    //! BatchedPageCopier::pageIndexLocation(): device memory for the kernel path, host
    //! memory for the copy-engine path, which builds its descriptors on the CPU.
    PageIndexPair const* pairs = nullptr;
    //! Number of pages to copy.
    uint32_t numPairs = 0;
};

//! Chooses and launches the host<->device page-copy kernel.
//!
//! Construction performs all platform detection and grid sizing once, for both directions, so the
//! launch path is branch-light. The constants are measured; the short version:
//!
//!   * in-flight bytes per CTA is the only kernel parameter that matters, and the knees are
//!     platform-independent: 32 KiB for offload, 64 KiB for onboard;
//!   * CTA count scales with the CPU-GPU link bandwidth, sized via Little's Law;
//!   * on H100-class PCIe parts the SM store path is far slower than the copy engine, so the
//!     kernel is disabled and callers should keep using cuMemcpyBatchAsync.
class BatchedPageCopier
{
public:
    //! Kernel shape and grid for one direction. `threads` and `ilp` are fixed; only `stages`
    //! (pipeline depth) and `ctas` vary.
    struct KernelConfig
    {
        int threads = 0;
        int stages = 0;
        int ilp = 0;
        int ctas = 0;
        //! stages * threads * ilp * 16.
        uint32_t inFlightBytes = 0;
        //! Dynamic shared memory required per CTA, in bytes. Equal to inFlightBytes.
        uint32_t sharedBytes = 0;
        //! False when the copy engine is expected to beat the kernel; caller should fall back.
        bool useKernel = false;
    };

    //! Platform facts discovered at construction. Exposed for logging and tests.
    struct Topology
    {
        //! The current device at construction time.
        int device = -1;
        int smVersion = 0;
        int smCount = 0;
        //! True for NVLink-C2C (Grace); false for discrete PCIe attachment.
        bool coherentLink = false;
        //! Per-GPU CPU-GPU link bandwidth, one direction, in GB/s.
        double linkBandwidthGBs = 0.0;
        //! Host NUMA node closest to this GPU, or -1 if unknown. Pinned cache-tier memory MUST be
        //! allocated here: remote placement costs 1.6x-2.9x, more than any kernel parameter.
        int hostNumaId = -1;
        //! Number of GPUs sharing `hostNumaId`. Affects achievable bandwidth under load, not the
        //! CTA count.
        int gpusOnSameHostNuma = 1;
    };

    //! Detection and the shared-memory opt-in below both apply to the *current* device, so there
    //! is no device parameter: construct on the device this copier will be used from.
    BatchedPageCopier();

    [[nodiscard]] KernelConfig const& config(CopyDirection direction) const noexcept
    {
        return direction == CopyDirection::kD2H ? mOffload : mOnboard;
    }

    [[nodiscard]] Topology const& topology() const noexcept
    {
        return mTopology;
    }

    //! True when the copy kernel is used; false when the copy engine is used instead.
    [[nodiscard]] bool kernelEnabled() const noexcept
    {
        return mOffload.useKernel || mOnboard.useKernel;
    }

    //! Where PoolCopyArgs::pairs must live. The kernel reads the pairs on the device; the
    //! copy-engine path expands them into descriptors on the CPU, so it needs them in host
    //! memory. Callers must query this once and allocate their index array accordingly --
    //! passing an array in the wrong space is not detectable here.
    [[nodiscard]] PageIndexLocation pageIndexLocation() const noexcept
    {
        return kernelEnabled() ? PageIndexLocation::kDevice : PageIndexLocation::kHost;
    }

    //! Callers never need to split a copy at a HostMem registration-chunk boundary.
    //!
    //! The copy-engine path hands the driver explicit per-copy descriptors, which must lie inside
    //! a single registered region -- but it is only selected when chunked registration is off, so
    //! the whole host tier is one region. When chunking IS in force the dispatcher selects the
    //! kernel, which reaches pinned host memory through ordinary loads and stores on a contiguous
    //! virtual range and is therefore indifferent to how the range was registered. Either way a
    //! page may straddle a chunk boundary safely, and the caller can drop the splitting loop.

    //! Performs one pool's copy on `stream`, via whichever path this platform selected.
    //!
    //! Any alignment is accepted. A layout whose addresses, strides and `bytesPerPage` are all
    //! multiples of 16 takes the tuned path; anything else falls back to a simple generic kernel,
    //! which is correct but much slower. Real pool layouts are 16-byte aligned.
    //!
    //! A pool group with several pools is handled by calling this once per pool on the SAME
    //! stream: stream ordering serialises them, so each call may use the full grid and no CTA
    //! budget has to be divided. (Coalesced K+V gives poolsPerGroup == 1 in the common case, so
    //! this usually is a single call anyway.)
    //!
    //! Const and thread-safe: everything the dispatcher needs is fixed at construction, and the
    //! copy-engine path keeps its descriptor scratch in thread-local storage.
    void launch(PoolCopyArgs const& args, CopyDirection direction, CUstream stream) const;

private:
    void detect();
    void computeConfigs();
    void launchKernel(PoolCopyArgs const& args, CopyDirection direction, CUstream stream) const;
    //! Alignment-agnostic fallback, used when the pool layout is not a multiple of 16 bytes.
    void launchGenericKernel(PoolCopyArgs const& args, CopyDirection direction, CUstream stream) const;
    void launchCopyEngine(PoolCopyArgs const& args, CUstream stream) const;

    Topology mTopology{};
    KernelConfig mOffload{};
    KernelConfig mOnboard{};
};

//! Host ranges registered with the driver in several pieces whose copies may cross from one piece to the next.
//!
//! The copy engine can reject a copy that spans two cuMemHostRegister registrations (it depends on the driver).
//! A host pool keeps its slots inside one registration by sizing its units to whole slots, but a host arena
//! (copy-based rebalancing) holds pools of different slot sizes in one range registered in fixed units, so some
//! of their pages straddle a unit boundary. Such a range is listed here, and BatchedPageCopier's copy-engine path
//! splits every copy at the unit boundaries it crosses. Kernels read registered host memory through its mapping,
//! where the units are contiguous, so they need no split.
void addHostCopySplitRange(MemAddress base, size_t size, size_t unitBytes);
void removeHostCopySplitRange(MemAddress base);

namespace detail
{

//! Appends, in ascending order, the offsets in (0, numBytes) at which a copy of numBytes at `address` crosses a
//! unit boundary of a range added with addHostCopySplitRange. Appends nothing for any other address.
void appendHostCopySplitOffsets(CUdeviceptr address, size_t numBytes, std::vector<size_t>& offsets);

} // namespace detail

//! Stages a host array into device memory, reading the source during the call.
//!
//! The source is read before this returns, so it need not be pinned, need not outlive the
//! call, and is left unchanged. The destination update stays asynchronous. That asymmetry is
//! why callers issue this on a helper stream: on a stream busy replaying the previous step,
//! the call could not complete until the stream reached it.
void copyBytesToDeviceSyncSource(CUdeviceptr dst, void const* src, size_t numBytes, CUstream stream);

//! `count` values of `T`, on the terms above.
template <typename T>
void copyToDeviceSyncSource(CUdeviceptr dst, T const* src, size_t count, CUstream stream)
{
    TLLM_CHECK_WITH_INFO(
        count <= std::numeric_limits<size_t>::max() / sizeof(T), "Host-to-device staging array is too large");
    copyBytesToDeviceSyncSource(dst, src, count * sizeof(T), stream);
}

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
