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

#include "qwen4_exp/csrc/fastSplitTopKSample.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"
#include "tensorrt_llm/modeling_v2/common/torchLibrary.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cstdint>
#include <mutex>
#include <optional>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace torch_ext
{

namespace
{

namespace tk = tensorrt_llm::kernels;
namespace kfs = kernels::fast_split_topk_sample;

constexpr int kMaxCachedDevices = 64;

struct ShardedDeviceEntry
{
    bool active{false};
    kfs::ShardedFastSampleParams params{};
    at::Tensor stateTensor{};
    at::Tensor fallbackTensor{};
};

std::mutex& registryMutex()
{
    static auto* m = new std::mutex();
    return *m;
}

std::array<ShardedDeviceEntry, kMaxCachedDevices>& shardedRegistry()
{
    static auto* reg = new std::array<ShardedDeviceEntry, kMaxCachedDevices>();
    return *reg;
}

void* getOrAllocDeviceWorkspace(int deviceIdx)
{
    TORCH_CHECK(0 <= deviceIdx && deviceIdx < kMaxCachedDevices, "Unsupported CUDA device index ", deviceIdx);
    // Heap-allocated once so process-exit static destruction never frees CUDA memory after runtime teardown.
    static auto* workspaces = new std::array<at::Tensor, kMaxCachedDevices>();

    {
        std::lock_guard<std::mutex> lock(registryMutex());
        if ((*workspaces)[deviceIdx].defined())
        {
            return (*workspaces)[deviceIdx].mutable_data_ptr();
        }
    }

    c10::cuda::CUDAGuard const guard(static_cast<c10::DeviceIndex>(deviceIdx));
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    cudaError_t const capErr
        = cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(deviceIdx).stream(), &captureStatus);
    bool const capturing = (capErr == cudaSuccess && captureStatus != cudaStreamCaptureStatusNone);
    auto buf = at::empty({static_cast<int64_t>(kfs::fastSplitTopKWorkspaceBytes())},
        at::TensorOptions().dtype(at::kByte).device(at::kCUDA, deviceIdx));
    if (capturing)
    {
        // Do not pin a graph-private pool allocation into the process-wide cache; callers warm up before capture.
        return buf.mutable_data_ptr();
    }

    std::lock_guard<std::mutex> lock(registryMutex());
    if (!(*workspaces)[deviceIdx].defined())
    {
        (*workspaces)[deviceIdx] = std::move(buf);
    }
    return (*workspaces)[deviceIdx].mutable_data_ptr();
}

int64_t shardedFastSampleIpcBytesOp(int64_t maxRows, int64_t shardCols)
{
    TORCH_CHECK(1 <= maxRows && maxRows <= kfs::kShardedMaxRows, "max_rows out of range: ", maxRows);
    TORCH_CHECK(
        kfs::kShardedMinShardCols <= shardCols && shardCols <= kfs::kShardedMaxShardCols && (shardCols % 64) == 0,
        "shard_cols must be in [", kfs::kShardedMinShardCols, ", ", kfs::kShardedMaxShardCols,
        "] and divisible by 64, got ", shardCols);
    return static_cast<int64_t>(
        kfs::shardedFastSampleIpcBytes(static_cast<int32_t>(maxRows), static_cast<int32_t>(shardCols)));
}

void registerShardedFastSample(int64_t deviceIndex, int64_t rank, int64_t shardCols, int64_t maxRows, int64_t p0,
    int64_t p1, int64_t p2, int64_t p3)
{
    int const dev = deviceIndex >= 0 ? static_cast<int>(deviceIndex) : static_cast<int>(at::cuda::current_device());
    TORCH_CHECK(0 <= dev && dev < kMaxCachedDevices, "Unsupported CUDA device index ", dev);
    if (p0 == 0)
    {
        std::lock_guard<std::mutex> lock(registryMutex());
        shardedRegistry()[dev] = ShardedDeviceEntry{};
        return;
    }
    TORCH_CHECK(0 <= rank && rank < kfs::kShardedTpSize, "rank must be in [0, 4), got ", rank);
    TORCH_CHECK(1 <= maxRows && maxRows <= kfs::kShardedMaxRows, "max_rows out of range: ", maxRows);
    TORCH_CHECK(
        kfs::kShardedMinShardCols <= shardCols && shardCols <= kfs::kShardedMaxShardCols && (shardCols % 64) == 0,
        "shard_cols must be in [", kfs::kShardedMinShardCols, ", ", kfs::kShardedMaxShardCols,
        "] and divisible by 64, got ", shardCols);
    int64_t const ptrs[kfs::kShardedTpSize] = {p0, p1, p2, p3};
    for (int q = 0; q < kfs::kShardedTpSize; ++q)
    {
        TORCH_CHECK(ptrs[q] != 0 && (ptrs[q] % 16) == 0, "peer IPC pointer ", q, " must be non-null and 16B-aligned");
    }

    c10::cuda::CUDAGuard const guard(static_cast<c10::DeviceIndex>(dev));
    auto stateTensor = at::zeros({4}, at::TensorOptions().dtype(at::kInt).device(at::kCUDA, dev));
    auto fallbackTensor = at::empty(
        {maxRows, kfs::kShardedTpSize * shardCols}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev));

    ShardedDeviceEntry entry;
    entry.active = true;
    entry.params.rank = static_cast<int32_t>(rank);
    entry.params.shardCols = static_cast<int32_t>(shardCols);
    entry.params.maxRows = static_cast<int32_t>(maxRows);
    entry.params.fastRegionWords = kfs::shardedFastSampleFastWords(static_cast<int32_t>(maxRows));
    for (int q = 0; q < kfs::kShardedTpSize; ++q)
    {
        entry.params.peerIpc[q] = reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(ptrs[q]));
    }
    entry.params.state = reinterpret_cast<uint32_t*>(stateTensor.mutable_data_ptr<int32_t>());
    entry.params.fallbackRows = fallbackTensor.mutable_data_ptr<float>();
    entry.stateTensor = std::move(stateTensor);
    entry.fallbackTensor = std::move(fallbackTensor);

    std::lock_guard<std::mutex> lock(registryMutex());
    shardedRegistry()[dev] = std::move(entry);
}

tk::FusedSamplingParams buildSamplingParams(at::Tensor const& logits, at::Tensor const& temperatures,
    at::Tensor const& topKs, at::Tensor const& topPs, at::Tensor const& minPs, std::optional<at::Tensor> const& seed,
    std::optional<at::Tensor> const& offset, double greedyThreshold)
{
    TORCH_CHECK(logits.dim() == 2, "logits must be [numRows, vocabSize], got ", logits.dim(), "D");
    TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
    TORCH_CHECK(logits.is_contiguous(), "logits must be contiguous");

    auto const numRows = static_cast<int32_t>(logits.size(0));
    auto const vocabSize = static_cast<int32_t>(logits.size(1));
    auto const dev = logits.device();

    auto checkRowVector = [numRows, dev](at::Tensor const& t, char const* name, at::ScalarType dtype)
    {
        TORCH_CHECK(t.is_cuda() && t.device() == dev, name, " must be on logits' CUDA device");
        TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype");
        TORCH_CHECK(t.dim() == 1 && t.size(0) >= numRows, name, " must be a 1D tensor of at least numRows entries");
        TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    };
    checkRowVector(temperatures, "temperatures", at::kFloat);
    checkRowVector(topKs, "top_ks", at::kInt);
    checkRowVector(topPs, "top_ps", at::kFloat);
    checkRowVector(minPs, "min_ps", at::kFloat);

    tk::FusedSamplingParams params;
    params.logits = logits.const_data_ptr();
    params.temperatures = temperatures.const_data_ptr<float>();
    params.topKs = topKs.const_data_ptr<int32_t>();
    params.topPs = topPs.const_data_ptr<float>();
    params.minPs = minPs.const_data_ptr<float>();
    params.greedyTemperatureThreshold = static_cast<float>(greedyThreshold);
    params.numRows = numRows;
    params.vocabSize = vocabSize;

    TORCH_CHECK(seed.has_value() == offset.has_value(), "seed and offset must be provided together");
    if (seed.has_value() && offset.has_value())
    {
        auto const& s = seed.value();
        auto const& o = offset.value();
        TORCH_CHECK(s.is_cuda() && o.is_cuda() && s.device() == dev && o.device() == dev,
            "seed and offset must be CUDA tensors on logits' device");
        TORCH_CHECK(s.scalar_type() == at::kLong && o.scalar_type() == at::kLong,
            "seed and offset must be int64 tensors (scalars are not CUDA-graph legal)");
        TORCH_CHECK(s.numel() == o.numel(), "seed and offset must have the same length");
        TORCH_CHECK(s.numel() == 1 || s.numel() >= numRows, "seed/offset must hold 1 or numRows entries");
        if (s.numel() > 1)
        {
            TORCH_CHECK(s.is_contiguous() && o.is_contiguous(), "multi-entry seed and offset must be contiguous");
        }
        params.seed = reinterpret_cast<uint64_t const*>(s.const_data_ptr<int64_t>());
        params.offset = reinterpret_cast<uint64_t const*>(o.const_data_ptr<int64_t>());
        params.perRowRng = s.numel() >= numRows;
    }
    return params;
}

at::Tensor fastSampleFromLogits(at::Tensor const& logits, at::Tensor const& temperatures, at::Tensor const& topKs,
    at::Tensor const& topPs, at::Tensor const& minPs, std::optional<at::Tensor> const& seed,
    std::optional<at::Tensor> const& offset, double greedyThreshold)
{
    auto params = buildSamplingParams(logits, temperatures, topKs, topPs, minPs, seed, offset, greedyThreshold);
    int const devIdx = logits.get_device();
    c10::cuda::CUDAGuard const guard(logits.device());
    auto tokens = at::empty({logits.size(0)}, logits.options().dtype(at::kInt));
    if (params.numRows == 0)
    {
        return tokens;
    }
    params.outputTokens = tokens.mutable_data_ptr<int32_t>();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(devIdx).stream();

    if (logits.scalar_type() == at::kBFloat16 && 0 <= devIdx && devIdx < kMaxCachedDevices)
    {
        kfs::ShardedFastSampleParams shardedParams{};
        bool useSharded = false;
        {
            std::lock_guard<std::mutex> lock(registryMutex());
            auto const& entry = shardedRegistry()[devIdx];
            if (entry.active && params.vocabSize == entry.params.shardCols && params.numRows <= entry.params.maxRows)
            {
                shardedParams = entry.params;
                useSharded = true;
            }
        }
        if (useSharded)
        {
            params.vocabSize = kfs::kShardedTpSize * shardedParams.shardCols;
            kfs::launchShardedFastSplitTopKSample(params, shardedParams, stream);
            return tokens;
        }
    }

    void* ws = nullptr;
    if (params.numRows <= kfs::kFastSampleMaxRows && params.vocabSize >= kfs::kFastSampleMinVocab
        && params.vocabSize <= kfs::kFastSampleMaxVocab)
    {
        ws = getOrAllocDeviceWorkspace(devIdx);
    }

    switch (logits.scalar_type())
    {
    case at::kFloat: kfs::launchFastSplitTopKSample<float>(params, ws, stream); break;
    case at::kHalf: kfs::launchFastSplitTopKSample<__half>(params, ws, stream); break;
    case at::kBFloat16: kfs::launchFastSplitTopKSample<__nv_bfloat16>(params, ws, stream); break;
    default: TORCH_CHECK(false, "fast_sample_from_logits does not support logits dtype ", logits.scalar_type());
    }
    return tokens;
}

void fastSampleWarmup(int64_t deviceIndex)
{
    int const dev = deviceIndex >= 0 ? static_cast<int>(deviceIndex) : static_cast<int>(at::cuda::current_device());
    (void) getOrAllocDeviceWorkspace(dev);
}

} // namespace

} // namespace torch_ext

TRTLLM_MV2_NAMESPACE_END

TRTLLM_MV2_LIBRARY_FRAGMENT(m)
{
    m.def(
        "fast_sample_from_logits(Tensor logits, Tensor temperatures, Tensor top_ks, "
        "Tensor top_ps, Tensor min_ps, Tensor? seed=None, Tensor? offset=None, "
        "float greedy_threshold=0.0) -> Tensor");
    m.def("fast_sample_warmup(int device_index=-1) -> ()");
    m.def("sharded_fast_sample_ipc_bytes(int max_rows, int shard_cols) -> int");
    m.def(
        "register_sharded_fast_sample(int device_index, int rank, int shard_cols, int max_rows, "
        "int p0, int p1, int p2, int p3) -> ()");
}

TRTLLM_MV2_LIBRARY_IMPL(CUDA, m)
{
    m.impl("fast_sample_from_logits", &TRTLLM_MV2_NS::torch_ext::fastSampleFromLogits);
}

TRTLLM_MV2_LIBRARY_IMPL(CompositeExplicitAutograd, m)
{
    m.impl("fast_sample_warmup", &TRTLLM_MV2_NS::torch_ext::fastSampleWarmup);
    m.impl("sharded_fast_sample_ipc_bytes", &TRTLLM_MV2_NS::torch_ext::shardedFastSampleIpcBytesOp);
    m.impl("register_sharded_fast_sample", &TRTLLM_MV2_NS::torch_ext::registerShardedFastSample);
}
