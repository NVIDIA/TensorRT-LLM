/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "cutlass_extensions/gemm_configs.h"

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/nativeMemory.h"
#include "tensorrt_llm/kernels/cutlass_kernels/include/allreduce_gemm_runner.h"
#include "tensorrt_llm/runtime/ipcNvlsMemory.h"
#include "tensorrt_llm/runtime/ipcNvlsMemoryTorch.h"
#include "tensorrt_llm/thop/thUtils.h"

#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/EmptyTensor.h>

#include <algorithm>
#include <array>
#include <c10/cuda/CUDAGuard.h>

#include <cstddef>
#include <cuda_fp16.h>

#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <vector>

using tensorrt_llm::kernels::opened_cutlass_kernels::GemmAllReduceImplRunner;
using tensorrt_llm::kernels::opened_cutlass_kernels::GemmAllReduceImplInterface;
using tensorrt_llm::kernels::opened_cutlass_kernels::GemmTypes;
using tensorrt_llm::kernels::opened_cutlass_kernels::PersistentWorkspaceInterface;

namespace
{
enum class GemmAllreduceRunnerKind : int64_t
{
    kDefault,
    kFp8BlockScale,
    kFp8Rowwise,
};

using LaunchConfigKey = std::array<int64_t, 6>;

LaunchConfigKey launchConfigKey(GemmAllReduceImplInterface::LaunchConfig const& config)
{
    return {static_cast<int64_t>(config.impl), static_cast<int64_t>(config.schedule),
        static_cast<int64_t>(config.tile_shape), static_cast<int64_t>(config.cluster_shape), config.MMA_SMs,
        config.transposed};
}

struct AllocationKey
{
    int64_t device_index;
    c10::StreamId stream_id;
    int64_t columns;
    std::set<int> group;
    uintptr_t rendezvous_identity{0};
    at::ScalarType input_dtype;
    at::ScalarType output_dtype;
    GemmAllreduceRunnerKind runner_kind{GemmAllreduceRunnerKind::kDefault};
    LaunchConfigKey launch_config;
    bool prepared{false};

    bool operator==(AllocationKey const& other) const
    {
        return device_index == other.device_index && stream_id == other.stream_id && columns == other.columns
            && group == other.group && rendezvous_identity == other.rendezvous_identity
            && input_dtype == other.input_dtype && output_dtype == other.output_dtype
            && runner_kind == other.runner_kind && launch_config == other.launch_config && prepared == other.prepared;
    }
};

struct AllocationKeyHash
{
    size_t operator()(AllocationKey const& key) const
    {
        size_t seed = 0;

        // Hash the device index
        hash_combine(seed, key.device_index);
        hash_combine(seed, key.stream_id);
        hash_combine(seed, key.columns);

        // Hash the set elements
        for (auto const& elem : key.group)
        {
            hash_combine(seed, elem);
        }
        hash_combine(seed, key.rendezvous_identity);
        hash_combine(seed, static_cast<int>(key.input_dtype));
        hash_combine(seed, static_cast<int>(key.output_dtype));
        hash_combine(seed, static_cast<int64_t>(key.runner_kind));
        hash_combine(seed, key.prepared);
        for (auto value : key.launch_config)
        {
            hash_combine(seed, value);
        }

        return seed;
    }

private:
    template <typename T>
    static void hash_combine(size_t& seed, T const& val)
    {
        seed ^= std::hash<T>()(val) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }
};

class IpcNvlsHandleWrapper
{
public:
    IpcNvlsHandleWrapper(size_t size, tensorrt_llm::runtime::IpcNvlsRendezvousPtr rendezvous)
        : mRendezvous(std::move(rendezvous))
    {
        TLLM_CHECK_WITH_INFO(mRendezvous != nullptr, "NVLS rendezvous must not be null");
        mHandle = mRendezvous->allocate(size);
    }

    tensorrt_llm::runtime::IpcNvlsHandle* getHandle() const
    {
        return mHandle;
    }

    ~IpcNvlsHandleWrapper()
    {
        tensorrt_llm::runtime::ipcNvlsFree(mHandle);
    }

private:
    tensorrt_llm::runtime::IpcNvlsRendezvousPtr mRendezvous;
    tensorrt_llm::runtime::IpcNvlsHandle* mHandle{nullptr};
};

std::once_flag init_flag;

size_t getPreferredWorkspaceSize()
{
    // 128MB
    static size_t preferredWorkspaceSize = 134217728;
    std::call_once(init_flag,
        [&]()
        {
            char const* envWorkspaceSize = std::getenv("TRTLLM_GEMM_ALLREDUCE_WORKSPACE_SIZE");
            size_t workspaceSize = 0;
            if (envWorkspaceSize != nullptr)
            {
                workspaceSize = std::atoi(envWorkspaceSize);
            }
            preferredWorkspaceSize = std::max(preferredWorkspaceSize, workspaceSize);
        });
    return preferredWorkspaceSize;
}

class GemmAllreduceNvlsMemoryManager
{
public:
    // Keep host collective order and GPU launch order together across streams.
    std::unique_lock<std::mutex> acquireLock()
    {
        return std::unique_lock<std::mutex>(mMutex);
    }

    at::cuda::CUDAEvent& completionEvent(AllocationKey const& key)
    {
        return mCompletionEvents[key.device_index];
    }

    int64_t bindingToken(AllocationKey const& key) const
    {
        return mEntries.at(key).token;
    }

    std::pair<PersistentWorkspaceInterface*, tensorrt_llm::runtime::IpcNvlsHandle*> preparedWorkspace(
        AllocationKey const& key, int64_t token, int64_t rows) const
    {
        // Never turn a local cache miss into a collective during execution.
        auto const found = mEntries.find(key);
        TORCH_CHECK(found != mEntries.end() && found->second.token == token,
            "GEMM+allreduce prepared binding does not match device, group, width, dtype or launch config");
        TORCH_CHECK(static_cast<size_t>(rows)
                <= getPreferredWorkspaceSize() / (key.columns * c10::elementSize(key.output_dtype)),
            "GEMM+allreduce input exceeds prepared workspace capacity; set "
            "TRTLLM_GEMM_ALLREDUCE_WORKSPACE_SIZE to at least ",
            static_cast<size_t>(rows) * key.columns * c10::elementSize(key.output_dtype), " bytes");
        return {found->second.workspace.get(), found->second.handle->getHandle()};
    }

    std::pair<PersistentWorkspaceInterface*, tensorrt_llm::runtime::IpcNvlsHandle*> getWorkspace(
        GemmAllReduceImplInterface* runner, GemmAllReduceImplInterface::ProblemArgs const& problem,
        AllocationKey const& key, at::ScalarType outputDtype,
        tensorrt_llm::runtime::IpcNvlsRendezvousPtr const& rendezvous, cudaStream_t stream)
    {
        int const m = std::get<0>(problem.problem_size);
        int const n = std::get<1>(problem.problem_size);
        TLLM_CHECK_WITH_INFO(m > 0 && n > 0, "GEMM dimensions must be positive");
        size_t const elementSize = c10::elementSize(outputDtype);
        size_t const requiredSize = static_cast<size_t>(m) * n * elementSize;
        size_t const capacity = getPreferredWorkspaceSize();
        auto found = mEntries.find(key);
        cudaStreamCaptureStatus captureStatus;
        TLLM_CUDA_CHECK(cudaStreamIsCapturing(stream, &captureStatus));
        if (captureStatus != cudaStreamCaptureStatusNone)
        {
            // Capture the same logical lane warmed collectively on all ranks.
            // Bindings never change, and entries are never evicted: captured
            // graphs retain valid workspace addresses even after later warmups.
            TLLM_CHECK_WITH_INFO(found != mEntries.end(),
                "GEMM+allreduce workspace and launch config must be warmed up on the capture stream before CUDA graph "
                "capture");
        }
        else
        {
            auto const groupKey = std::make_tuple(key.device_index, key.group, key.rendezvous_identity);
            auto const nextSlot = mNextSlot[groupKey];
            int64_t const slot = found == mEntries.end() ? -1 : found->second.slot;
            // Row-parallel shards may have different local K; only the shared
            // output shape and workspace binding must agree across ranks.
            std::vector<int64_t> metadata{m, n, static_cast<int64_t>(key.input_dtype),
                static_cast<int64_t>(key.output_dtype), static_cast<int64_t>(key.runner_kind),
                static_cast<int64_t>(capacity), key.prepared};
            auto const configOffset = metadata.size();
            metadata.insert(metadata.end(), key.launch_config.begin(), key.launch_config.end());
            auto const bindingOffset = metadata.size();
            metadata.insert(metadata.end(), {slot, nextSlot, mEntriesPerDevice[key.device_index] < kMaxSlotsPerDevice});
            auto const peers = rendezvous->allGather(metadata);
            bool available = true;
            for (int peer = 0; peer < rendezvous->size(); ++peer)
            {
                auto const offset = peer * metadata.size();
                TLLM_CHECK_WITH_INFO(
                    std::equal(metadata.begin(), metadata.begin() + configOffset, peers.begin() + offset),
                    "GEMM+allreduce workspace descriptors must match across ranks");
                TLLM_CHECK_WITH_INFO(std::equal(key.launch_config.begin(), key.launch_config.end(),
                                         peers.begin() + offset + configOffset),
                    "GEMM+allreduce launch configurations must match across ranks");
                TLLM_CHECK_WITH_INFO(
                    peers[offset + bindingOffset] == slot && peers[offset + bindingOffset + 1] == nextSlot,
                    "GEMM+allreduce stream bindings differ across ranks; warm a new stream on every rank together");
                available = available && peers[offset + bindingOffset + 2];
            }
            TLLM_CHECK_WITH_INFO(requiredSize <= capacity,
                "Please set TRTLLM_GEMM_ALLREDUCE_WORKSPACE_SIZE to at least %zu bytes", requiredSize);
            if (found == mEntries.end())
            {
                // A fixed bound includes all streams, widths, dtypes and groups
                // on the device. Do not evict: even idle entries may be embedded
                // in a CUDA graph. Each slot has one capacity-sized output and
                // one fixed-size persistent workspace (including staging).
                if (!available && key.prepared)
                {
                    // Preparation reports agreed exhaustion without throwing,
                    // so callers can settle their fallback before inference.
                    return {nullptr, nullptr};
                }
                TLLM_CHECK_WITH_INFO(available,
                    "GEMM+allreduce workspace slot limit (%zu per device) reached; captured entries cannot be evicted",
                    kMaxSlotsPerDevice);
                try
                {
                    tensorrt_llm::common::NativeMemoryLabelScope const nativeMemoryLabel(
                        tensorrt_llm::common::nativeMemoryLabels::kGemmAllreduceNvls);
                    auto handle = std::make_shared<IpcNvlsHandleWrapper>(capacity, rendezvous);
                    GemmAllReduceImplInterface::ProblemArgs maxProblem;
                    int const maxM = capacity / (n * elementSize);
                    maxProblem.argProblemShape(maxM, n, 512, 1)
                        .argRanks(problem.rank, problem.ranks)
                        .argLaunchConfig(problem.launch_config);
                    auto workspace = runner->getPersistentWorkspace(maxProblem);
                    workspace->allocate();
                    found
                        = mEntries.emplace(key, Entry{nextSlot, mNextToken++, std::move(workspace), std::move(handle)})
                              .first;
                }
                catch (tensorrt_llm::runtime::IpcNvlsAllocationError const& error)
                {
                    if (key.prepared && error.result() == CUDA_ERROR_OUT_OF_MEMORY)
                    {
                        // The allocation outcome is already agreed by every rank.
                        return {nullptr, nullptr};
                    }
                    throw;
                }
                catch (tensorrt_llm::runtime::IpcNvlsUnsupportedError const&)
                {
                    if (key.prepared)
                    {
                        return {nullptr, nullptr};
                    }
                    throw;
                }
                ++mNextSlot[groupKey];
                ++mEntriesPerDevice[key.device_index];
            }
        }
        TLLM_CHECK_WITH_INFO(requiredSize <= capacity,
            "Please set TRTLLM_GEMM_ALLREDUCE_WORKSPACE_SIZE to at least %zu bytes", requiredSize);
        return {found->second.workspace.get(), found->second.handle->getHandle()};
    }

private:
    static constexpr size_t kMaxSlotsPerDevice = 16;

    struct Entry
    {
        int64_t slot;
        int64_t token;
        std::shared_ptr<PersistentWorkspaceInterface> workspace;
        std::shared_ptr<IpcNvlsHandleWrapper> handle;
    };

    std::mutex mMutex;
    int64_t mNextToken{0};
    std::map<int64_t, at::cuda::CUDAEvent> mCompletionEvents;
    std::unordered_map<AllocationKey, Entry, AllocationKeyHash> mEntries;
    std::map<std::tuple<int64_t, std::set<int>, uintptr_t>, int64_t> mNextSlot;
    std::map<int64_t, size_t> mEntriesPerDevice;
};

GemmAllreduceNvlsMemoryManager* getGemmAllreduceNvlsMemoryManager()
{
    static GemmAllreduceNvlsMemoryManager gNvlsMemoryManager;
    return &gNvlsMemoryManager;
}

int64_t prepareGemmImpl(GemmAllReduceImplInterface* runner, GemmAllReduceImplInterface::LaunchConfig const& config,
    int64_t columns, int64_t deviceIndex, at::ScalarType inputDtype, at::ScalarType outputDtype,
    tensorrt_llm::runtime::IpcNvlsRendezvousPtr const& rendezvous, GemmAllreduceRunnerKind runnerKind, int rank,
    std::set<int> const& group)
{
    TORCH_CHECK(columns > 0, "GEMM N dimension must be positive");
    auto const stream = at::cuda::getCurrentCUDAStream(deviceIndex);
    c10::cuda::CUDAGuard const deviceGuard(stream.device());
    cudaStreamCaptureStatus captureStatus;
    TLLM_CUDA_CHECK(cudaStreamIsCapturing(stream, &captureStatus));
    TORCH_CHECK(
        captureStatus == cudaStreamCaptureStatusNone, "GEMM+allreduce preparation must run before CUDA graph capture");
    // Prepared bindings are independent of stream and M, in a namespace
    // distinct from the raw runner's default-stream bindings.
    AllocationKey key{stream.device_index(), 0, columns, group, rendezvous->identity(), inputDtype, outputDtype,
        runnerKind, launchConfigKey(config), true};
    GemmAllReduceImplInterface::ProblemArgs problem;
    problem.argProblemShape(1, columns, 128, 1).argRanks(rank, group).argLaunchConfig(config);
    auto* manager = getGemmAllreduceNvlsMemoryManager();
    auto lock = manager->acquireLock();
    auto const [workspace, handle] = manager->getWorkspace(runner, problem, key, outputDtype, rendezvous, stream);
    return workspace ? manager->bindingToken(key) : -1;
}

at::Tensor runGemmImpl(GemmAllReduceImplInterface* runner, GemmAllReduceImplInterface::ProblemArgs& problem,
    at::ScalarType inputDtype, at::ScalarType outputDtype, c10::cuda::CUDAStream stream,
    tensorrt_llm::runtime::IpcNvlsRendezvousPtr rendezvous = nullptr,
    GemmAllreduceRunnerKind runnerKind = GemmAllreduceRunnerKind::kDefault, int64_t preparedToken = -1)
{
    c10::cuda::CUDAGuard const deviceGuard(stream.device());
    TORCH_CHECK(std::get<1>(problem.problem_size) > 0 && std::get<2>(problem.problem_size) > 0,
        "GEMM N and K dimensions must be positive");
    if (std::get<0>(problem.problem_size) == 0 && preparedToken < 0)
    {
        return at::detail::empty_cuda(
            {0, std::get<1>(problem.problem_size)}, outputDtype, stream.device(), std::nullopt);
    }
    if (!rendezvous)
    {
        rendezvous = tensorrt_llm::runtime::makeMpiIpcNvlsRendezvous(problem.ranks);
    }
    AllocationKey key{stream.device_index(), stream.id(), std::get<1>(problem.problem_size), problem.ranks,
        rendezvous->identity(), inputDtype, outputDtype, runnerKind, launchConfigKey(problem.launch_config)};
    if (preparedToken >= 0)
    {
        key.stream_id = 0;
        key.prepared = true;
    }
    auto* manager = getGemmAllreduceNvlsMemoryManager();
    auto lock = manager->acquireLock();
    auto [workspace, handle] = preparedToken >= 0
        ? manager->preparedWorkspace(key, preparedToken, std::get<0>(problem.problem_size))
        : manager->getWorkspace(runner, problem, key, outputDtype, rendezvous, stream);
    cudaStreamCaptureStatus captureStatus;
    TLLM_CUDA_CHECK(cudaStreamIsCapturing(stream, &captureStatus));
    at::cuda::CUDAEvent* completion = nullptr;
    if (captureStatus == cudaStreamCaptureStatusNone)
    {
        // Cooperative kernels may occupy the whole device. Keep eager calls in
        // collective host order so ranks cannot run different stream generations
        // while each waits for the other. Graph replay ordering is caller-owned.
        completion = &manager->completionEvent(key);
        completion->block(stream);
    }
    auto D = at::detail::empty_cuda({std::get<0>(problem.problem_size), std::get<1>(problem.problem_size)}, outputDtype,
        stream.device(), std::nullopt);
    if (std::get<0>(problem.problem_size) == 0)
    {
        return D;
    }
    problem.argD((void*) handle->uc_ptr, (void*) handle->mc_ptr, (void**) handle->ipc_uc_ptrs.data());
    problem.argWorkspace(workspace);
    runner->run(problem, stream);
    size_t dSize
        = std::get<0>(problem.problem_size) * std::get<1>(problem.problem_size) * c10::elementSize(outputDtype);
    TLLM_CUDA_CHECK(cudaMemcpyAsync(
        D.data_ptr(), reinterpret_cast<void const*>(handle->uc_ptr), dSize, cudaMemcpyDeviceToDevice, stream));
    if (completion)
    {
        completion->record(stream);
    }
    return D;
}
} // namespace

namespace torch_ext
{

class Fp4GemmAllreduceRunner : public torch::CustomClassHolder
{
public:
    explicit Fp4GemmAllreduceRunner(at::ScalarType outputDtype, int64_t rank, torch::List<int64_t> group)
        : mOutputDtype(outputDtype)
        , mRank(rank)
    {
        for (int64_t groupRank : group)
        {
            mGroup.insert(static_cast<int>(groupRank));
        }
        initializeRunner();
    }

#ifdef USING_OSS_CUTLASS_ALLREDUCE_GEMM
    void setProcessGroup(c10::intrusive_ptr<c10d::ProcessGroup> processGroup)
    {
        mRendezvous = tensorrt_llm::runtime::makeTorchDistIpcNvlsRendezvous(std::move(processGroup));
        mRank = mRendezvous->rank();
        mGroup.clear();
        for (int rank = 0; rank < mRendezvous->size(); ++rank)
        {
            mGroup.insert(rank);
        }
        initializeRunner();
    }
#endif

    at::Tensor runGemm(at::Tensor const& mat1, at::Tensor const& mat2, at::Tensor const& mat1Scale,
        at::Tensor const& mat2Scale, at::Tensor const& alpha, int64_t configIdx) const
    {
        return runGemmBound(mat1, mat2, mat1Scale, mat2Scale, alpha, configIdx, -1);
    }

    int64_t prepareGemm(int64_t columns, int64_t deviceIndex, int64_t configIdx) const
    {
        configIdx = configIdx < 0 ? 0 : configIdx;
        TORCH_CHECK(configIdx < static_cast<int64_t>(mConfigs.size()), "configIdx out of bounds");
        auto rendezvous = mRendezvous ? mRendezvous : tensorrt_llm::runtime::makeMpiIpcNvlsRendezvous(mGroup);
        return prepareGemmImpl(mRunner.get(), mConfigs[configIdx], columns, deviceIndex, at::ScalarType::Byte,
            mOutputDtype, rendezvous, GemmAllreduceRunnerKind::kDefault, mRank, mGroup);
    }

    at::Tensor runPrepared(at::Tensor const& mat1, at::Tensor const& mat2, at::Tensor const& mat1Scale,
        at::Tensor const& mat2Scale, at::Tensor const& alpha, int64_t configIdx, int64_t token) const
    {
        TORCH_CHECK(token >= 0, "Invalid GEMM+allreduce prepared binding token");
        return runGemmBound(mat1, mat2, mat1Scale, mat2Scale, alpha, configIdx, token);
    }

    at::Tensor runGemmBound(at::Tensor const& mat1, at::Tensor const& mat2, at::Tensor const& mat1Scale,
        at::Tensor const& mat2Scale, at::Tensor const& alpha, int64_t configIdx, int64_t token) const
    {
        if (configIdx < 0)
        {
            configIdx = 0;
        }

        TORCH_CHECK(configIdx < int64_t(mConfigs.size()), "configIdx out of bounds");
        const int64_t M = mat1.size(0);
        const int64_t N = mat2.size(0);
        const int64_t K = mat1.size(1) * 2;

        GemmAllReduceImplInterface::ProblemArgs problemArgs;
        problemArgs.argProblemShape(M, N, K, 1)
            .argA(mat1.data_ptr())
            .argB(mat2.data_ptr())
            .argAScale(mat1Scale.data_ptr())
            .argBScale(mat2Scale.data_ptr())
            .argC(nullptr)
            .argAlphaPtr(reinterpret_cast<float const*>(alpha.const_data_ptr()))
            .argBeta(0.f)
            .argRanks(mRank, mGroup)
            .argLaunchConfig(mConfigs[configIdx]);

        auto stream = at::cuda::getCurrentCUDAStream(mat1.get_device());
        return runGemmImpl(mRunner.get(), problemArgs, mat1.scalar_type(), mOutputDtype, stream, mRendezvous,
            GemmAllreduceRunnerKind::kDefault, token);
    }

    int64_t getNumConfigs() const
    {
        return static_cast<int64_t>(mConfigs.size());
    }

private:
    template <typename Traits>
    void createRunner()
    {
#ifdef USING_OSS_CUTLASS_ALLREDUCE_GEMM
        if (mRendezvous)
        {
            mRunner = std::make_shared<GemmAllReduceImplRunner<Traits>>(mRendezvous);
            return;
        }
#endif
        mRunner = std::make_shared<GemmAllReduceImplRunner<Traits>>();
    }

    void initializeRunner()
    {
        if (mOutputDtype == at::ScalarType::Half)
        {
            using Traits = GemmTypes<cutlass::float_e2m1_t, cutlass::float_e2m1_t, cutlass::half_t, cutlass::half_t,
                cutlass::float_ue4m3_t, cutlass::float_ue4m3_t, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor,
                cutlass::layout::RowMajor, cutlass::layout::RowMajor>;
            createRunner<Traits>();
        }
        else if (mOutputDtype == at::ScalarType::BFloat16)
        {
            using Traits = GemmTypes<cutlass::float_e2m1_t, cutlass::float_e2m1_t, cutlass::bfloat16_t,
                cutlass::bfloat16_t, cutlass::float_ue4m3_t, cutlass::float_ue4m3_t, cutlass::layout::RowMajor,
                cutlass::layout::ColumnMajor, cutlass::layout::RowMajor, cutlass::layout::RowMajor>;
            createRunner<Traits>();
        }
        else
        {
            TLLM_THROW("Unsupported output dtype: %s", torch::toString(mOutputDtype));
        }
        mConfigs = mRunner->getSupportedLaunchConfigs();
    }

    at::ScalarType mOutputDtype;
    tensorrt_llm::runtime::IpcNvlsRendezvousPtr mRendezvous;
    int mRank;
    std::set<int> mGroup;
    std::shared_ptr<GemmAllReduceImplInterface> mRunner{nullptr};
    std::vector<GemmAllReduceImplInterface::LaunchConfig> mConfigs;
};

#ifdef USING_OSS_CUTLASS_ALLREDUCE_GEMM
class Fp8BlockScaleGemmAllreduceRunner : public torch::CustomClassHolder
{
public:
    Fp8BlockScaleGemmAllreduceRunner(at::ScalarType outputDtype, c10::intrusive_ptr<c10d::ProcessGroup> processGroup)
        : mOutputDtype(outputDtype)
        , mRendezvous(tensorrt_llm::runtime::makeTorchDistIpcNvlsRendezvous(std::move(processGroup)))
        , mRank(mRendezvous->rank())
    {
        constexpr int kMaxRanks = 8;
        TORCH_CHECK(mRendezvous->size() <= kMaxRanks, "FP8 block-scale GEMM+allreduce supports at most eight ranks");
        for (int rank = 0; rank < mRendezvous->size(); ++rank)
        {
            mGroup.insert(rank);
        }

        auto const smVersion = tensorrt_llm::common::getSMVersion();
        if (smVersion == 90 && outputDtype == at::ScalarType::BFloat16)
        {
            using Traits = GemmTypes<cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::bfloat16_t,
                cutlass::bfloat16_t, float, float, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor,
                cutlass::layout::RowMajor, cutlass::layout::RowMajor>;
            mRunner = std::make_shared<GemmAllReduceImplRunner<Traits>>(mRendezvous);
        }
        else
        {
            TLLM_THROW("FP8 block-scale GEMM+allreduce supports only BF16 output on SM90; got output dtype %s on SM%d",
                torch::toString(outputDtype), smVersion);
        }
        mConfigs = mRunner->getSupportedLaunchConfigs();
    }

    int64_t prepareGemm(int64_t columns, int64_t deviceIndex, int64_t configIdx) const
    {
        configIdx = configIdx < 0 ? 0 : configIdx;
        TORCH_CHECK(configIdx < static_cast<int64_t>(mConfigs.size()), "configIdx out of bounds");
        return prepareGemmImpl(mRunner.get(), mConfigs[configIdx], columns, deviceIndex, at::ScalarType::Float8_e4m3fn,
            mOutputDtype, mRendezvous, GemmAllreduceRunnerKind::kFp8BlockScale, mRank, mGroup);
    }

    at::Tensor runGemm(at::Tensor const& mat1, at::Tensor const& mat2, at::Tensor const& mat1Scale,
        at::Tensor const& mat2Scale, int64_t configIdx) const
    {
        return runGemmBound(mat1, mat2, mat1Scale, mat2Scale, configIdx, -1);
    }

    at::Tensor runPrepared(at::Tensor const& mat1, at::Tensor const& mat2, at::Tensor const& mat1Scale,
        at::Tensor const& mat2Scale, int64_t configIdx, int64_t token) const
    {
        TORCH_CHECK(token >= 0, "Invalid GEMM+allreduce prepared binding token");
        return runGemmBound(mat1, mat2, mat1Scale, mat2Scale, configIdx, token);
    }

    at::Tensor runGemmBound(at::Tensor const& mat1, at::Tensor const& mat2, at::Tensor const& mat1Scale,
        at::Tensor const& mat2Scale, int64_t configIdx, int64_t token) const
    {
        TORCH_CHECK(
            mat1.scalar_type() == at::ScalarType::Float8_e4m3fn && mat2.scalar_type() == at::ScalarType::Float8_e4m3fn,
            "FP8 block-scale GEMM+allreduce operands must be float8_e4m3fn");
        TORCH_CHECK(mat1.dim() == 2 && mat2.dim() == 2, "FP8 block-scale GEMM+allreduce inputs must be matrices");
        TORCH_CHECK(mat1.size(1) == mat2.size(1), "FP8 block-scale GEMM+allreduce K dimensions must match");
        TORCH_CHECK(
            mat1.is_contiguous() && mat2.is_contiguous(), "FP8 block-scale GEMM+allreduce inputs must be contiguous");
        TORCH_CHECK(mat1.is_cuda() && mat2.is_cuda(), "FP8 block-scale GEMM+allreduce inputs must be CUDA tensors");
        TORCH_CHECK(mat1.get_device() == mat2.get_device(),
            "FP8 block-scale GEMM+allreduce operands must be on the same device");
        TORCH_CHECK(mat1Scale.is_cuda() && mat2Scale.is_cuda(), "FP8 block scale factors must be CUDA tensors");
        TORCH_CHECK(mat1Scale.get_device() == mat1.get_device() && mat2Scale.get_device() == mat1.get_device(),
            "FP8 block scale factors and operands must be on the same device");
        TORCH_CHECK(
            mat1Scale.is_contiguous() && mat2Scale.is_contiguous(), "FP8 block scale factors must be contiguous");
        TORCH_CHECK(
            mat1Scale.scalar_type() == at::ScalarType::Float && mat2Scale.scalar_type() == at::ScalarType::Float,
            "SM90 FP8 block-scale GEMM+allreduce requires FP32 scales");
        auto const m = mat1.size(0);
        auto const n = mat2.size(0);
        auto const kBlocks = (mat1.size(1) + 127) / 128;
        auto const paddedM = (m + 3) / 4 * 4;
        auto const nBlocks = (n + 127) / 128;
        TORCH_CHECK(
            mat1Scale.numel() >= paddedM * kBlocks, "SM90 FP8 activation scale tensor is too small for the GEMM shape");
        TORCH_CHECK(
            mat2Scale.numel() >= nBlocks * kBlocks, "SM90 FP8 weight scale tensor is too small for the GEMM shape");
        if (configIdx < 0)
        {
            configIdx = 0;
        }
        TORCH_CHECK(configIdx < static_cast<int64_t>(mConfigs.size()), "configIdx out of bounds");

        GemmAllReduceImplInterface::ProblemArgs problemArgs;
        problemArgs.argProblemShape(mat1.size(0), mat2.size(0), mat1.size(1), 1)
            .argA(mat1.data_ptr())
            .argB(mat2.data_ptr())
            .argAScale(mat1Scale.data_ptr())
            .argBScale(mat2Scale.data_ptr())
            .argC(nullptr)
            .argAlpha(1.0F)
            .argBeta(0.0F)
            .argRanks(mRank, mGroup)
            .argLaunchConfig(mConfigs[configIdx]);

        auto stream = at::cuda::getCurrentCUDAStream(mat1.get_device());
        return runGemmImpl(mRunner.get(), problemArgs, at::ScalarType::Float8_e4m3fn, mOutputDtype, stream, mRendezvous,
            GemmAllreduceRunnerKind::kFp8BlockScale, token);
    }

    int64_t getNumConfigs() const
    {
        return static_cast<int64_t>(mConfigs.size());
    }

private:
    at::ScalarType mOutputDtype;
    tensorrt_llm::runtime::IpcNvlsRendezvousPtr mRendezvous;
    int mRank;
    std::set<int> mGroup;
    std::shared_ptr<GemmAllReduceImplInterface> mRunner;
    std::vector<GemmAllReduceImplInterface::LaunchConfig> mConfigs;
};

class GemmAllreduceRunner : public torch::CustomClassHolder
{
public:
    GemmAllreduceRunner(
        at::ScalarType inputDtype, at::ScalarType outputDtype, c10::intrusive_ptr<c10d::ProcessGroup> processGroup)
        : mInputDtype(inputDtype)
        , mOutputDtype(outputDtype)
        , mRendezvous(tensorrt_llm::runtime::makeTorchDistIpcNvlsRendezvous(std::move(processGroup)))
        , mRank(mRendezvous->rank())
    {
        // The dense collective stores peer pointers in fixed eight-entry arrays.
        constexpr int kMaxRanks = 8;
        TORCH_CHECK(mRendezvous->size() <= kMaxRanks, "Dense GEMM+allreduce supports at most eight ranks");
        for (int rank = 0; rank < mRendezvous->size(); ++rank)
        {
            mGroup.insert(rank);
        }

        if (inputDtype == at::ScalarType::Half && outputDtype == at::ScalarType::Half)
        {
            using Traits = GemmTypes<cutlass::half_t, cutlass::half_t, cutlass::half_t, cutlass::half_t, void, void,
                cutlass::layout::RowMajor, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor,
                cutlass::layout::RowMajor>;
            mRunner = std::make_shared<GemmAllReduceImplRunner<Traits>>(mRendezvous);
        }
        else if (inputDtype == at::ScalarType::BFloat16 && outputDtype == at::ScalarType::BFloat16)
        {
            using Traits = GemmTypes<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t,
                void, void, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor,
                cutlass::layout::RowMajor>;
            mRunner = std::make_shared<GemmAllReduceImplRunner<Traits>>(mRendezvous);
        }
        else if (inputDtype == at::ScalarType::Float8_e4m3fn)
        {
            TLLM_THROW("Per-tensor FP8 GEMM+allreduce requires scales and is not supported by this runner");
        }
        else
        {
            TLLM_THROW("Unsupported GEMM+allreduce dtype combination: input=%s, output=%s", torch::toString(inputDtype),
                torch::toString(outputDtype));
        }
        mConfigs = mRunner->getSupportedLaunchConfigs();
    }

    int64_t prepareGemm(int64_t columns, int64_t deviceIndex, int64_t configIdx) const
    {
        configIdx = configIdx < 0 ? 0 : configIdx;
        TORCH_CHECK(configIdx < static_cast<int64_t>(mConfigs.size()), "configIdx out of bounds");
        return prepareGemmImpl(mRunner.get(), mConfigs[configIdx], columns, deviceIndex, mInputDtype, mOutputDtype,
            mRendezvous, GemmAllreduceRunnerKind::kDefault, mRank, mGroup);
    }

    at::Tensor runGemm(at::Tensor const& mat1, at::Tensor const& mat2, int64_t configIdx) const
    {
        return runGemmBound(mat1, mat2, configIdx, -1);
    }

    at::Tensor runPrepared(at::Tensor const& mat1, at::Tensor const& mat2, int64_t configIdx, int64_t token) const
    {
        TORCH_CHECK(token >= 0, "Invalid GEMM+allreduce prepared binding token");
        return runGemmBound(mat1, mat2, configIdx, token);
    }

    at::Tensor runGemmBound(at::Tensor const& mat1, at::Tensor const& mat2, int64_t configIdx, int64_t token) const
    {
        TORCH_CHECK(mat1.is_cuda() && mat2.is_cuda(), "GEMM+allreduce inputs must be CUDA tensors");
        TORCH_CHECK(mat1.device() == mat2.device(), "GEMM+allreduce inputs must be on the same CUDA device");
        TORCH_CHECK(mat1.dim() == 2 && mat2.dim() == 2, "GEMM+allreduce inputs must be matrices");
        TORCH_CHECK(mat1.scalar_type() == mInputDtype && mat2.scalar_type() == mInputDtype,
            "GEMM+allreduce operand dtypes must match the runner input dtype");
        TORCH_CHECK(mat1.is_contiguous() && mat2.is_contiguous(), "GEMM+allreduce inputs must be contiguous");
        TORCH_CHECK(mat1.size(1) == mat2.size(1), "GEMM+allreduce K dimensions must match");
        if (configIdx < 0)
        {
            configIdx = 0;
        }
        TORCH_CHECK(configIdx < static_cast<int64_t>(mConfigs.size()), "configIdx out of bounds");

        int64_t const M = mat1.size(0);
        int64_t const N = mat2.size(0);
        int64_t const K = mat1.size(1);

        GemmAllReduceImplInterface::ProblemArgs problemArgs;
        problemArgs.argProblemShape(M, N, K, 1)
            .argA(mat1.data_ptr())
            .argB(mat2.data_ptr())
            .argC(nullptr)
            .argAlpha(1.0F)
            .argBeta(0.0F)
            .argRanks(mRank, mGroup)
            .argLaunchConfig(mConfigs[configIdx]);

        auto stream = at::cuda::getCurrentCUDAStream(mat1.get_device());
        return runGemmImpl(mRunner.get(), problemArgs, mInputDtype, mOutputDtype, stream, mRendezvous,
            GemmAllreduceRunnerKind::kDefault, token);
    }

    int64_t getNumConfigs() const
    {
        return static_cast<int64_t>(mConfigs.size());
    }

private:
    at::ScalarType mInputDtype;
    at::ScalarType mOutputDtype;
    tensorrt_llm::runtime::IpcNvlsRendezvousPtr mRendezvous;
    int mRank;
    std::set<int> mGroup;
    std::shared_ptr<GemmAllReduceImplInterface> mRunner;
    std::vector<GemmAllReduceImplInterface::LaunchConfig> mConfigs;
};

//! FP8 GEMM with per-token activation scales and per-channel weight scales, fused with the all-reduce of its output:
//! out = AllReduce(act_scale[m] * weight_scale[n] * (act @ weight^T) + bias[n]). Only group rank 0 adds the bias.
class Fp8RowwiseGemmAllreduceRunner : public torch::CustomClassHolder
{
public:
    Fp8RowwiseGemmAllreduceRunner(at::ScalarType outputDtype, c10::intrusive_ptr<c10d::ProcessGroup> processGroup)
        : mOutputDtype(outputDtype)
        , mRendezvous(tensorrt_llm::runtime::makeTorchDistIpcNvlsRendezvous(std::move(processGroup)))
        , mRank(mRendezvous->rank())
    {
        // The dense collective stores peer pointers in fixed eight-entry arrays.
        constexpr int kMaxRanks = 8;
        TORCH_CHECK(mRendezvous->size() <= kMaxRanks, "FP8 rowwise GEMM+allreduce supports at most eight ranks");
        for (int rank = 0; rank < mRendezvous->size(); ++rank)
        {
            mGroup.insert(rank);
        }

        auto const smVersion = tensorrt_llm::common::getSMVersion();
        TORCH_CHECK(smVersion == 90, "FP8 rowwise GEMM+allreduce supports only SM90; got SM", smVersion);
        if (outputDtype == at::ScalarType::BFloat16)
        {
            using Traits = GemmTypes<cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::bfloat16_t,
                cutlass::bfloat16_t, void, void, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor,
                cutlass::layout::RowMajor, cutlass::layout::RowMajor>;
            mRunner = std::make_shared<GemmAllReduceImplRunner<Traits>>(mRendezvous);
        }
        else if (outputDtype == at::ScalarType::Half)
        {
            using Traits = GemmTypes<cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::half_t, cutlass::half_t,
                void, void, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor,
                cutlass::layout::RowMajor>;
            mRunner = std::make_shared<GemmAllReduceImplRunner<Traits>>(mRendezvous);
        }
        else
        {
            TLLM_THROW("FP8 rowwise GEMM+allreduce supports BF16 or FP16 output; got %s", torch::toString(outputDtype));
        }
        mConfigs = mRunner->getSupportedLaunchConfigs();
        TORCH_CHECK(!mConfigs.empty(), "FP8 rowwise GEMM+allreduce has no launch configuration");
        // A negative tactic selects the config with the largest tile along the tokens (the caller's M, which
        // transposed configs map to the kernel's N), first on ties. It does not depend on the problem shape, so
        // prepare and run resolve it to the same binding.
        auto const tokenTile = [](GemmAllReduceImplInterface::LaunchConfig const& config)
        {
            auto const shape = tensorrt_llm::cutlass_extensions::enum_to_shape_tuple(config.tile_shape);
            return config.transposed ? std::get<1>(shape) : std::get<0>(shape);
        };
        mDefaultConfig = *std::max_element(mConfigs.begin(), mConfigs.end(),
            [&](auto const& lhs, auto const& rhs) { return tokenTile(lhs) < tokenTile(rhs); });
    }

    int64_t prepareGemm(int64_t columns, int64_t deviceIndex, int64_t configIdx) const
    {
        // Runs reject N % 8 != 0 too, and the problem shape holds N as an int; fail here before taking one of the
        // device's binding slots.
        TORCH_CHECK(columns % 8 == 0 && columns <= std::numeric_limits<int>::max(),
            "FP8 rowwise GEMM+allreduce needs N % 8 == 0 and N <= INT_MAX; got N=", columns);
        return prepareGemmImpl(mRunner.get(), resolveConfig(configIdx), columns, deviceIndex,
            at::ScalarType::Float8_e4m3fn, mOutputDtype, mRendezvous, GemmAllreduceRunnerKind::kFp8Rowwise, mRank,
            mGroup);
    }

    at::Tensor runGemm(at::Tensor const& act, at::Tensor const& weight, at::Tensor const& actScale,
        at::Tensor const& weightScale, std::optional<at::Tensor> const& bias, int64_t configIdx) const
    {
        return runGemmBound(act, weight, actScale, weightScale, bias, configIdx, -1);
    }

    at::Tensor runPrepared(at::Tensor const& act, at::Tensor const& weight, at::Tensor const& actScale,
        at::Tensor const& weightScale, std::optional<at::Tensor> const& bias, int64_t configIdx, int64_t token) const
    {
        TORCH_CHECK(token >= 0, "Invalid GEMM+allreduce prepared binding token");
        return runGemmBound(act, weight, actScale, weightScale, bias, configIdx, token);
    }

    at::Tensor runGemmBound(at::Tensor const& act, at::Tensor const& weight, at::Tensor const& actScale,
        at::Tensor const& weightScale, std::optional<at::Tensor> const& bias, int64_t configIdx, int64_t token) const
    {
        TORCH_CHECK(
            act.scalar_type() == at::ScalarType::Float8_e4m3fn && weight.scalar_type() == at::ScalarType::Float8_e4m3fn,
            "FP8 rowwise GEMM+allreduce operands must be float8_e4m3fn");
        TORCH_CHECK(act.dim() == 2 && weight.dim() == 2, "FP8 rowwise GEMM+allreduce operands must be matrices");
        TORCH_CHECK(act.is_cuda() && act.device() == weight.device(),
            "FP8 rowwise GEMM+allreduce operands must be on the same CUDA device");
        TORCH_CHECK(
            act.is_contiguous() && weight.is_contiguous(), "FP8 rowwise GEMM+allreduce operands must be contiguous");
        int64_t const M = act.size(0);
        int64_t const N = weight.size(0);
        int64_t const K = act.size(1);
        TORCH_CHECK(weight.size(1) == K, "FP8 rowwise GEMM+allreduce K dimensions must match");
        // ProblemArgs takes int extents.
        TORCH_CHECK(M <= std::numeric_limits<int>::max() && N <= std::numeric_limits<int>::max()
                && K <= std::numeric_limits<int>::max(),
            "FP8 rowwise GEMM+allreduce extents must fit in int; got M=", M, ", N=", N, ", K=", K);
        // TMA needs 16-byte aligned operands and rows; the all-reduce moves 8-element vectors of each output row.
        TORCH_CHECK(K % 16 == 0, "FP8 rowwise GEMM+allreduce needs K % 16 == 0; got K=", K);
        TORCH_CHECK(N % 8 == 0, "FP8 rowwise GEMM+allreduce needs N % 8 == 0; got N=", N);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(act.data_ptr()) % 16 == 0
                && reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
            "FP8 rowwise GEMM+allreduce operands must be 16-byte aligned");
        auto checkVector = [&](at::Tensor const& t, at::ScalarType dtype, int64_t numel, char const* name)
        {
            TORCH_CHECK(t.scalar_type() == dtype, name, " must be ", dtype, "; got ", t.scalar_type());
            TORCH_CHECK(t.device() == act.device(), name, " must be on the operands' device");
            TORCH_CHECK(t.is_contiguous() && t.numel() == numel, name, " must be contiguous with ", numel,
                " elements; got shape ", t.sizes());
        };
        checkVector(actScale, at::ScalarType::Float, M, "act_scale");
        checkVector(weightScale, at::ScalarType::Float, N, "weight_scale");
        if (bias.has_value())
        {
            checkVector(*bias, mOutputDtype, N, "bias");
        }

        GemmAllReduceImplInterface::ProblemArgs problemArgs;
        problemArgs.argProblemShape(M, N, K, 1)
            .argA(act.data_ptr())
            .argB(weight.data_ptr())
            .argAScale(actScale.data_ptr())
            .argBScale(weightScale.data_ptr())
            .argBias(bias.has_value() ? bias->data_ptr() : nullptr)
            .argC(nullptr)
            .argAlpha(1.0F)
            .argBeta(0.0F)
            .argRanks(mRank, mGroup)
            .argLaunchConfig(resolveConfig(configIdx));

        auto stream = at::cuda::getCurrentCUDAStream(act.get_device());
        return runGemmImpl(mRunner.get(), problemArgs, at::ScalarType::Float8_e4m3fn, mOutputDtype, stream, mRendezvous,
            GemmAllreduceRunnerKind::kFp8Rowwise, token);
    }

    int64_t getNumConfigs() const
    {
        return static_cast<int64_t>(mConfigs.size());
    }

private:
    GemmAllReduceImplInterface::LaunchConfig const& resolveConfig(int64_t configIdx) const
    {
        if (configIdx < 0)
        {
            return mDefaultConfig;
        }
        TORCH_CHECK(configIdx < static_cast<int64_t>(mConfigs.size()), "configIdx out of bounds");
        return mConfigs[configIdx];
    }

    at::ScalarType mOutputDtype;
    tensorrt_llm::runtime::IpcNvlsRendezvousPtr mRendezvous;
    int mRank;
    std::set<int> mGroup;
    std::shared_ptr<GemmAllReduceImplInterface> mRunner;
    std::vector<GemmAllReduceImplInterface::LaunchConfig> mConfigs;
    GemmAllReduceImplInterface::LaunchConfig mDefaultConfig;
};
#endif // USING_OSS_CUTLASS_ALLREDUCE_GEMM

} // namespace torch_ext

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def("gemm_allreduce_workspace_size() -> int", []() { return static_cast<int64_t>(getPreferredWorkspaceSize()); });
    auto fp4Runner = m.class_<torch_ext::Fp4GemmAllreduceRunner>("Fp4GemmAllreduceRunner");
    fp4Runner.def(torch::init<at::ScalarType, int64_t, torch::List<int64_t>>());
#ifdef USING_OSS_CUTLASS_ALLREDUCE_GEMM
    fp4Runner.def("set_process_group", &torch_ext::Fp4GemmAllreduceRunner::setProcessGroup);
#endif
    fp4Runner.def("run_gemm", &torch_ext::Fp4GemmAllreduceRunner::runGemm)
        .def("prepare_gemm", &torch_ext::Fp4GemmAllreduceRunner::prepareGemm)
        .def("run_prepared", &torch_ext::Fp4GemmAllreduceRunner::runPrepared)
        .def("get_num_configs", &torch_ext::Fp4GemmAllreduceRunner::getNumConfigs);
#ifdef USING_OSS_CUTLASS_ALLREDUCE_GEMM
    m.class_<torch_ext::Fp8BlockScaleGemmAllreduceRunner>("Fp8BlockScaleGemmAllreduceRunner")
        .def(torch::init<at::ScalarType, c10::intrusive_ptr<c10d::ProcessGroup>>())
        .def("prepare_gemm", &torch_ext::Fp8BlockScaleGemmAllreduceRunner::prepareGemm)
        .def("run_prepared", &torch_ext::Fp8BlockScaleGemmAllreduceRunner::runPrepared)
        .def("run_gemm", &torch_ext::Fp8BlockScaleGemmAllreduceRunner::runGemm)
        .def("get_num_configs", &torch_ext::Fp8BlockScaleGemmAllreduceRunner::getNumConfigs);

    m.class_<torch_ext::GemmAllreduceRunner>("GemmAllreduceRunner")
        .def(torch::init<at::ScalarType, at::ScalarType, c10::intrusive_ptr<c10d::ProcessGroup>>())
        .def("prepare_gemm", &torch_ext::GemmAllreduceRunner::prepareGemm)
        .def("run_prepared", &torch_ext::GemmAllreduceRunner::runPrepared)
        .def("run_gemm", &torch_ext::GemmAllreduceRunner::runGemm)
        .def("get_num_configs", &torch_ext::GemmAllreduceRunner::getNumConfigs);

    m.class_<torch_ext::Fp8RowwiseGemmAllreduceRunner>("Fp8RowwiseGemmAllreduceRunner")
        .def(torch::init<at::ScalarType, c10::intrusive_ptr<c10d::ProcessGroup>>())
        .def("prepare_gemm", &torch_ext::Fp8RowwiseGemmAllreduceRunner::prepareGemm)
        .def("run_prepared", &torch_ext::Fp8RowwiseGemmAllreduceRunner::runPrepared)
        .def("run_gemm", &torch_ext::Fp8RowwiseGemmAllreduceRunner::runGemm)
        .def("get_num_configs", &torch_ext::Fp8RowwiseGemmAllreduceRunner::getNumConfigs);
#endif
}
