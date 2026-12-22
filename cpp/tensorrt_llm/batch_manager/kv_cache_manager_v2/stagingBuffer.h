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

#include "kv_cache_manager_v2/common.h"
#include "kv_cache_manager_v2/utils/cudaEvent.h"
#include "kv_cache_manager_v2/utils/staticHostMem.h"

#include <cstddef>
#include <cuda.h>
#include <list>
#include <memory>
#include <optional>
#include <variant>

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{

class StagingBufferManager;

enum class StagingBufferMemory
{
    kPinnedHost,
    kDevice,
};

struct DeviceDeleter
{
    void operator()(void* ptr) const noexcept;
};

template <typename T = std::byte>
using CudaUniqPtr = std::unique_ptr<T, DeviceDeleter>;

template <typename T = std::byte>
CudaUniqPtr<T> allocateDeviceMemory(size_t size)
{
    // Null for an empty request, which cuMemAlloc refuses: a caller whose size is a
    // computed extent can then allocate unconditionally and hold null for "none".
    CUdeviceptr ptr = 0;
    if (size != 0)
    {
        cuCheck(cuMemAlloc(&ptr, sizeof(T) * size));
    }
    return CudaUniqPtr<T>{reinterpret_cast<T*>(ptr)};
}

struct StagingBufferRange;

//! RAII handle to a slice of a StagingBufferManager's buffer.
//!
//! On construction, reserves a size-granular, address-aligned byte range. A stream value makes reused-range waits
//! asynchronous on that stream; nullopt synchronizes reused ranges before returning. The stream then identifies where
//! asynchronous access to this lease is ordered. nullopt means no asynchronous access is outstanding. On destruction,
//! a stream-owned range is retired with an event recorded on that stream; a nullopt-owned range is immediately
//! reusable.
class StagingBuffer
{
public:
    StagingBuffer(StagingBufferManager& manager, size_t minSize, size_t maxSize, size_t sizeGranularity,
        size_t alignment, std::optional<CUstream> stream);
    ~StagingBuffer() noexcept;

    StagingBuffer(StagingBuffer const&) = delete;
    StagingBuffer& operator=(StagingBuffer const&) = delete;
    StagingBuffer(StagingBuffer&&) = delete;
    StagingBuffer& operator=(StagingBuffer&&) = delete;

    [[nodiscard]] MemAddress address() const noexcept;

    [[nodiscard]] size_t size() const noexcept;

    [[nodiscard]] std::optional<CUstream> stream() const noexcept
    {
        return mStream;
    }

    //! Transfers access ordering to stream. Switching between streams inserts an event dependency; switching from a
    //! stream to nullopt synchronizes it. Switching from nullopt to a stream inserts no synchronization, so the caller
    //! must finish synchronous access before the transition.
    void setStream(std::optional<CUstream> stream);

    //! Retires this lease with \p event on destruction instead of recording on stream(). Used when an asynchronous
    //! host-concluded transfer holds the lease past the lifetime of the stream it was acquired on.
    void setCompletionEvent(CachedCudaEvent event) noexcept;

private:
    friend class StagingBufferManager;

    StagingBuffer(StagingBufferManager& manager, StagingBufferRange* range, std::optional<CUstream> stream) noexcept;

    StagingBufferManager& mManager;
    StagingBufferRange* mRange{nullptr};
    std::optional<CUstream> mStream;
    bool mUseExplicitEvent{false};
    CachedCudaEvent mExplicitEvent{CachedCudaEvent::makeNull()};
};

//! Ring-buffer allocator over pinned host or device memory.
//!
//! acquire(..., stream) inserts waits for prior users on stream and returns without host synchronization.
//! acquire(..., nullopt) synchronizes prior users before returning. The returned StagingBuffer retains the same
//! optional stream and uses it to protect the range when the lease is retired.
//!
//! Not thread-safe, by design. Every instance is owned by a single KvCacheManager and is reached
//! only through that manager's migration paths, which run under its exclusive lock; the class
//! therefore does no locking of its own. A caller that reaches acquire() while holding only a
//! shared lock races silently — there is no internal lock to deadlock against.
class StagingBufferManager
{
public:
    StagingBufferManager(size_t size, StagingBufferMemory memory);
    ~StagingBufferManager() noexcept;

    StagingBufferManager(StagingBufferManager const&) = delete;
    StagingBufferManager& operator=(StagingBufferManager const&) = delete;
    StagingBufferManager(StagingBufferManager&&) = delete;
    StagingBufferManager& operator=(StagingBufferManager&&) = delete;

    //! Acquires a staging slice. Callers must serialize; see the class comment.
    //! \param minSize Minimum required bytes.
    //! \param maxSize Best-effort upper bound.
    //! \param sizeGranularity Required positive size multiple in bytes.
    //! \param alignment Required power-of-two address alignment in bytes.
    StagingBuffer acquire(
        size_t minSize, size_t maxSize, size_t sizeGranularity, size_t alignment, std::optional<CUstream> stream);

    //! Like acquire(), returning nullptr instead of throwing when no contiguous retired range fits \p minSize.
    [[nodiscard]] std::unique_ptr<StagingBuffer> tryAcquire(
        size_t minSize, size_t maxSize, size_t sizeGranularity, size_t alignment, std::optional<CUstream> stream);

    [[nodiscard]] size_t totalSize() const noexcept
    {
        return mSize;
    }

    [[nodiscard]] size_t freeBytes() const noexcept;

    [[nodiscard]] MemAddress baseAddress() const noexcept;

    [[nodiscard]] StagingBufferMemory memory() const noexcept;

private:
    friend class StagingBuffer;

    StagingBufferRange* reserveOrNull(
        size_t minSize, size_t maxSize, size_t sizeGranularity, size_t alignment, std::optional<CUstream> stream);
    StagingBufferRange* reserve(
        size_t minSize, size_t maxSize, size_t sizeGranularity, size_t alignment, std::optional<CUstream> stream);
    void retire(StagingBufferRange* range, CachedCudaEvent readyEvent) noexcept;

    size_t mSize;
    std::variant<StaticHostMem, CudaUniqPtr<std::byte>> mMemoryOwner;
    // Full spatial partition; retired fragments retain their previous temporal owner event.
    std::list<StagingBufferRange> mRanges;
    std::list<StagingBufferRange>::iterator mHead;
};

} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
