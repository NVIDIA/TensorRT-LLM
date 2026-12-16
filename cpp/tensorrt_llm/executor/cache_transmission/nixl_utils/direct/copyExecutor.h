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

#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/copyPlan.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/cudaDriverOps.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/localMemory.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/reaper.h"
#include "tensorrt_llm/executor/cache_transmission/nixl_utils/direct/regionMapping.h"
#include "tensorrt_llm/executor/transferAgent.h"

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace tensorrt_llm::executor::kv_cache::direct
{

class CopyExecutor;

//! What a submission keeps alive until its copy is proven complete.
struct CopyPins
{
    std::vector<std::shared_ptr<RegionMapping>> mappings;
    std::vector<std::shared_ptr<LocalRegion const>> local;
};

//! An SM kernel plan: pinned host staging and the device copy the kernel reads. A submission owns it until its copy
//! is proven complete.
struct PlanBuffer
{
    void* host{nullptr};
    CUdeviceptr device{0};
    std::size_t capacity{0};
};

//! The completion of one submission. It owns the event, the plan buffer and the pins. It releases them only once the
//! copy is proven complete: by its status, or by the reaper when nobody polls the status. A completion that is never
//! proven keeps them, because a copy can still use them. They are leaked when it is destroyed.
class CopyCompletion final : public PendingCompletion
{
public:
    //! Runs once, without locks, when the copy is proven failed or its completion cannot be proven. It gets the
    //! failure text of the status.
    using OnFailure = std::function<void(std::string const& message)>;

    CopyCompletion(std::shared_ptr<CopyExecutor> executor, CopyPins pins, OnFailure onFailure) noexcept;
    ~CopyCompletion() override;
    CopyCompletion(CopyCompletion const&) = delete;
    CopyCompletion& operator=(CopyCompletion const&) = delete;

    //! Enqueued; completion is `event`.
    void arm(CUevent event, std::optional<PlanBuffer> plan) noexcept;
    //! The stream operation `call` (a string literal) failed with `result` after the first stream operation. Completion
    //! is `event` when it could still be recorded behind the failed work, else a drain of `stream` on the reaper
    //! thread. Reports kFAILURE once proven.
    void armFailed(
        char const* call, CUresult result, CUstream stream, CUevent event, std::optional<PlanBuffer> plan) noexcept;
    //! Nothing was enqueued: release everything now.
    void cancel() noexcept;

    Progress poll(bool mayBlock) override;

    [[nodiscard]] TransferState state() const;
    [[nodiscard]] std::string message() const;

private:
    void releaseLocked(CopyPins& released) noexcept;

    mutable std::mutex mMutex;
    std::shared_ptr<CopyExecutor> mExecutor;
    CopyPins mPins;
    OnFailure mOnFailure;
    bool mArmed{false};
    CUevent mEvent{nullptr};
    CUstream mDrainStream{nullptr};
    std::optional<PlanBuffer> mPlan;
    //! The stream operation that failed, or nullptr.
    char const* mFailedCall{nullptr};
    CUresult mFailedResult{CUDA_SUCCESS};
    CUresult mCompletionResult{CUDA_SUCCESS};
    Progress mProgress{Progress::kPending};
};

//! The TransferStatus of a direct peer copy.
class DirectCopyStatus final : public TransferStatus
{
public:
    explicit DirectCopyStatus(std::shared_ptr<CopyCompletion> completion) noexcept;

    [[nodiscard]] bool isCompleted() const override;
    TransferState wait(int64_t timeoutMs = -1) const override;
    //! True once the copy is proven complete and its pins are released.
    [[nodiscard]] bool release() override;
    [[nodiscard]] std::string getLastStatusStr() const override;

private:
    std::shared_ptr<CopyCompletion> mCompletion;
};

//! Streams, events and plan buffers of the copies, and the enqueue of one submission. Every SM kernel copy runs on
//! one stream, so at most `smKernelMaxCtas` CTAs copy at any time; copy engine copies use the other streams.
class CopyExecutor : public std::enable_shared_from_this<CopyExecutor>
{
public:
    //! Create the streams and get the SM copy kernel. Returns nullptr and sets `error` when either fails.
    [[nodiscard]] static std::shared_ptr<CopyExecutor> create(std::shared_ptr<DeviceContext> device,
        std::shared_ptr<Reaper> reaper, std::uint32_t smKernelMaxCtas, std::string& error);

    ~CopyExecutor();
    CopyExecutor(CopyExecutor const&) = delete;
    CopyExecutor& operator=(CopyExecutor const&) = delete;

    //! Enqueue `segments` on `path`. Returns the status that owns the completion. Returns nullptr and sets `error`
    //! when nothing reached a stream; the caller then uses bounce or NIXL. Every allocation happens before the first
    //! stream operation; from that operation on, nothing throws. The status and `onFailure` report a later failure.
    [[nodiscard]] std::unique_ptr<TransferStatus> enqueue(CopyPath path, std::vector<CopySegment> const& segments,
        CopyPins pins, CopyCompletion::OnFailure onFailure, std::string& error);

    [[nodiscard]] CudaDriverOps const& ops() const noexcept
    {
        return mDevice->ops();
    }

    [[nodiscard]] CUresult query(CUevent event) const noexcept;
    [[nodiscard]] CUresult synchronize(CUstream stream) const noexcept;
    void recycleEvent(CUevent event) noexcept;
    void recyclePlan(PlanBuffer plan) noexcept;

private:
    static constexpr std::size_t kCopyEngineStreams = 2;

    CopyExecutor(std::shared_ptr<DeviceContext> device, std::shared_ptr<Reaper> reaper, std::uint32_t smKernelMaxCtas);
    [[nodiscard]] CUresult acquireEvent(CUevent& event) noexcept;
    [[nodiscard]] CUresult acquirePlan(std::size_t bytes, PlanBuffer& plan) noexcept;

    std::shared_ptr<DeviceContext> mDevice;
    std::shared_ptr<Reaper> mReaper;
    std::uint32_t mSmKernelMaxCtas;
    CUfunction mCopyKernel{nullptr};
    //! CUDA stream calls are thread-safe, and each submission has its own event and plan buffer.
    CUstream mSmStream{nullptr};
    std::array<CUstream, kCopyEngineStreams> mCopyEngineStreams{};
    std::atomic<std::size_t> mNextCopyEngineStream{0};

    std::mutex mPoolMutex;
    std::vector<CUevent> mFreeEvents;
    std::vector<PlanBuffer> mFreePlans;
};

} // namespace tensorrt_llm::executor::kv_cache::direct
