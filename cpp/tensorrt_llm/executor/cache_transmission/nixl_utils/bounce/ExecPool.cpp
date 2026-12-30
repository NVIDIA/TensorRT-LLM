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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/bounce/ExecPool.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/logger.h"

namespace tensorrt_llm::executor::kv_cache::bounce
{

ExecPool::ExecPool(std::uint32_t count, std::size_t maxDescsPerChunk, int deviceId, bool useZeroCopyArguments,
    BounceConfig::StreamPriority priority, bool blockingSyncEvents)
    : mDeviceId(deviceId)
{
    TLLM_CHECK_WITH_INFO(count > 0, "ExecPool: count must be > 0");
    TLLM_CUDA_CHECK(cudaSetDevice(mDeviceId));
    // Separate device kernel scratch (20 B/entry: uint64 src, uint64 dst, uint32 size) from pinned
    // host staging (24 B/entry: CUdeviceptr src, CUdeviceptr dst, size_t size) so cuMemcpyBatchAsync
    // uses the host buffer without inflating device scratch when zero-copy arguments are off.
    std::size_t const scratchBytes = maxDescsPerChunk * (2 * sizeof(std::uint64_t) + sizeof(std::uint32_t));
    std::size_t const hostPinnedBytes = maxDescsPerChunk * (2 * sizeof(std::uint64_t) + sizeof(std::size_t));
    // Gather/scatter copies sit on the KV-transfer critical path but share the GPU with model
    // kernels (prefill/decode). At default priority a copy kernel queues behind those (measured
    // ~260us avg, >1ms tail, vs ~65us of actual copy time). Greatest priority lets its blocks be
    // scheduled as soon as any SM frees up, without preempting running work.
    int leastPriority = 0;
    int greatestPriority = 0;
    TLLM_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority));
    int streamPriority = 0;
    switch (priority)
    {
    case BounceConfig::StreamPriority::kGreatest: streamPriority = greatestPriority; break;
    case BounceConfig::StreamPriority::kDefault: streamPriority = 0; break;
    }
    mCtxs.resize(count);
    // A mid-loop TLLM_CUDA_CHECK throw would skip the destructor (the object is not fully
    // constructed), leaking every stream/event/buffer allocated so far -> clean up and rethrow.
    try
    {
        for (std::uint32_t i = 0; i < count; ++i)
        {
            auto& c = mCtxs[i];
            c.id = i;
            c.maxPlanEntries = maxDescsPerChunk;
            c.scratchBytes = scratchBytes;
            c.hostPinnedBytes = hostPinnedBytes;
            if (!useZeroCopyArguments)
            {
                // Device staging for the H2D'd plan arrays; under zero-copy the kernel reads them
                // from hostPinnedDev and this buffer would never be touched.
                TLLM_CUDA_CHECK(cudaMalloc(&c.scratch, scratchBytes));
            }
            // Map the pinned buffer when kernels should read plan arrays in place without an H2D copy.
            TLLM_CUDA_CHECK(cudaHostAlloc(
                &c.hostPinned, hostPinnedBytes, useZeroCopyArguments ? cudaHostAllocMapped : cudaHostAllocDefault));
            if (useZeroCopyArguments)
            {
                TLLM_CUDA_CHECK(cudaHostGetDevicePointer(&c.hostPinnedDev, c.hostPinned, 0));
            }
            TLLM_CUDA_CHECK(cudaStreamCreateWithPriority(&c.stream, cudaStreamNonBlocking, streamPriority));
            TLLM_CUDA_CHECK(cudaEventCreateWithFlags(
                &c.event, cudaEventDisableTiming | (blockingSyncEvents ? cudaEventBlockingSync : 0u)));
            mFree.push_back(i);
        }
    }
    catch (...)
    {
        destroyContexts();
        throw;
    }
}

ExecPool::~ExecPool()
{
    destroyContexts();
}

void ExecPool::destroyContexts()
{
    // Select the owning device before freeing; otherwise CUDA teardown targets the current device of
    // this thread. Must not throw (runs from the destructor and the constructor's failure path), so
    // every cleanup uses the warn-only check. Fields of never-initialized contexts are nullptr.
    TLLM_CUDA_CHECK_WARN(cudaSetDevice(mDeviceId));
    for (auto& c : mCtxs)
    {
        if (c.scratch != nullptr)
        {
            TLLM_CUDA_CHECK_WARN(cudaFree(c.scratch));
        }
        if (c.hostPinned != nullptr)
        {
            TLLM_CUDA_CHECK_WARN(cudaFreeHost(c.hostPinned)); // also frees its hostPinnedDev alias
        }
        if (c.stream != nullptr)
        {
            TLLM_CUDA_CHECK_WARN(cudaStreamDestroy(c.stream));
        }
        if (c.event != nullptr)
        {
            TLLM_CUDA_CHECK_WARN(cudaEventDestroy(c.event));
        }
    }
    mCtxs.clear();
    mFree.clear();
}

ExecCtx* ExecPool::tryAcquire()
{
    std::lock_guard<std::mutex> lk(mMu);
    if (mFree.empty())
    {
        return nullptr;
    }
    std::uint32_t const id = mFree.front();
    mFree.pop_front();
    return &mCtxs[id];
}

void ExecPool::release(ExecCtx* ctx)
{
    if (ctx == nullptr)
    {
        return;
    }
    std::lock_guard<std::mutex> lk(mMu);
    mFree.push_back(ctx->id);
}

std::size_t ExecPool::freeCount()
{
    std::lock_guard<std::mutex> lk(mMu);
    return mFree.size();
}

} // namespace tensorrt_llm::executor::kv_cache::bounce
