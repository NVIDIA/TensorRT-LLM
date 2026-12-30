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

#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/batch.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/config.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/introspection.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/sparseCacheKernels.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{

using namespace tensorrt_llm::batch_manager::kv_cache_manager_v2;

bool initCudaContext()
{
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0 && cudaSetDevice(0) == cudaSuccess
        && cudaFree(nullptr) == cudaSuccess;
}

struct DevI32
{
    int32_t* ptr = nullptr;
    size_t n = 0;

    explicit DevI32(std::vector<int32_t> const& init)
        : n(init.size())
    {
        EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(int32_t)), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(ptr, init.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice), cudaSuccess);
    }

    ~DevI32()
    {
        cudaFree(ptr);
    }

    std::vector<int32_t> host() const
    {
        std::vector<int32_t> out(n);
        EXPECT_EQ(cudaMemcpy(out.data(), ptr, n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        return out;
    }
};

void captureAndReplay(cudaStream_t stream, auto&& fn)
{
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    fn();
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_NE(graph, nullptr);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

TEST(KvCacheManagerV2SparseOffloadTest, MergeVerifyColdCaptureRequiresOptInAboveDefaultSmem)
{
    if (!initCudaContext())
    {
        GTEST_SKIP() << "No CUDA device available";
    }

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto const cuStream = reinterpret_cast<CUstream>(stream);
    constexpr int32_t kWideQ = 4;
    constexpr int32_t kWideK = 2048;
    constexpr int32_t kWideWidth = kWideQ * kWideK;

    std::vector<int32_t> hostTopk(kWideWidth, -1);
    hostTopk[0] = 7;
    hostTopk[1] = 42;
    hostTopk[2] = 7;
    hostTopk[kWideK] = 42;
    hostTopk[kWideK + 1] = 99;

    DevI32 dTopk(hostTopk), dLengths({128}), dSelected(std::vector<int32_t>(kWideWidth, -1)), dUnits({0}),
        dRemap(std::vector<int32_t>(kWideWidth, -1)), dBatchRows({0}), dActiveCount({1}), dHistoryLengths({100});

    auto makeMerge = [&](int32_t qLen, int32_t k)
    {
        int64_t const w = static_cast<int64_t>(qLen) * k;
        return MergeVerifySelectionsArgs{dTopk.ptr, dLengths.ptr, dSelected.ptr, dUnits.ptr, dRemap.ptr, 1, qLen, k, 1,
            w, k, 1, 1, w, 1, 1, w, k, 1};
    };
    auto makeFused = [&](int32_t qLen, int32_t k)
    {
        int64_t const w = static_cast<int64_t>(qLen) * k;
        return MergeAndSelectVerifyHistoryArgs{dTopk.ptr, dLengths.ptr, dBatchRows.ptr, dActiveCount.ptr,
            dHistoryLengths.ptr, dSelected.ptr, dUnits.ptr, dRemap.ptr, 1, 1, qLen, k, qLen * k, 1, w, k, 1, 1, 1, 1, w,
            1, 1, w, k, 1};
    };
    auto expectColdReject = [&](auto&& launchFn)
    {
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        EXPECT_THROW(launchFn(), std::runtime_error);
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        if (graph != nullptr)
        {
            ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
        }
    };

    auto const wideMerge = makeMerge(kWideQ, kWideK);
    auto const wideFused = makeFused(kWideQ, kWideK);
    expectColdReject([&]() { launchMergeVerifySelections(wideMerge, cuStream); });
    expectColdReject([&]() { launchMergeAndSelectVerifyHistory(wideFused, cuStream); });

    // Cold capture within the default 48 KiB SMEM limit still succeeds.
    captureAndReplay(stream, [&]() { launchMergeVerifySelections(makeMerge(1, 1024), cuStream); });
    auto const smallSel = dSelected.host();
    EXPECT_EQ(smallSel[0], 7);
    EXPECT_EQ(smallSel[1], 42);
    EXPECT_EQ(smallSel[2], -1);

    size_t const needed = mergeVerifySelectionsSmemBytes(kWideWidth);
    if (mergeVerifySelectionsSmemLimitBytes() >= needed && mergeAndSelectVerifyHistorySmemLimitBytes() >= needed)
    {
        captureAndReplay(stream, [&]() { launchMergeVerifySelections(wideMerge, cuStream); });
        auto const mergeSel = dSelected.host();
        auto const mergeRemap = dRemap.host();
        EXPECT_EQ(dUnits.host()[0], 128);
        EXPECT_EQ(mergeSel[0], 7);
        EXPECT_EQ(mergeSel[1], 42);
        EXPECT_EQ(mergeSel[2], -1);
        EXPECT_EQ(mergeSel[kWideK], -1);
        EXPECT_EQ(mergeSel[kWideK + 1], 99);
        EXPECT_EQ(mergeRemap[2], 0);
        EXPECT_EQ(mergeRemap[kWideK], 1);

        captureAndReplay(stream, [&]() { launchMergeAndSelectVerifyHistory(wideFused, cuStream); });
        auto const fusedSel = dSelected.host();
        EXPECT_EQ(dUnits.host()[0], 128);
        EXPECT_EQ(fusedSel[0], 7);
        EXPECT_EQ(fusedSel[1], 42);
        EXPECT_EQ(fusedSel[2], -1);
        EXPECT_EQ(fusedSel[kWideK + 1], 99);
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(KvCacheManagerV2SparseOffloadTest, FlushSparseUnitsCoversUnalignedPartialUnitAdvance)
{
    if (!initCudaContext())
    {
        GTEST_SKIP() << "No CUDA device available";
    }

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto const cuStream = reinterpret_cast<CUstream>(stream);
    std::vector<IndexTableSpec> const tables
        = {IndexTableSpec{.buffers = {BufferId{0, "index"}}}, IndexTableSpec{.buffers = {BufferId{0, "value"}}}};

    auto runAdvance = [&](int maxInputTokens, int target, bool expectThrow)
    {
        KVCacheManagerConfig config;
        config.tokensPerBlock = 64;
        config.hostSparsePoolQuota = 16ULL << 20;
        config.cacheTiers.emplace_back(GpuCacheTierConfig{16ULL << 20});
        config.cacheTiers.emplace_back(HostCacheTierConfig{8ULL << 20});
        config.layers.emplace_back(AttentionLayerConfig{.layerId = 0,
            .buffers = {BufferConfig{.role = "index", .size = 4096, .isSparse = false},
                BufferConfig{.role = "value", .size = 4096, .isSparse = true, .sparseWriteBackGranularity = 1}},
            .sparseCache = SparseCacheConfig{.numSelectedBlocks = 4,
                .maxCachedUnits = 16,
                .unitTokens = 64,
                .includePartialUnits = true,
                .maxInputTokens = maxInputTokens}});

        auto manager = std::make_shared<KvCacheManager>(std::move(config));
        auto kvCache = manager->createKvCache();
        ASSERT_TRUE(kvCache->resume(cuStream));
        ASSERT_TRUE(kvCache->resize(63, 63));
        Batch batch(*manager, cuStream, tables, 1, 4, std::nullopt, 2);
        batch.addKvCache(*kvCache);
        ASSERT_EQ(batch.resize({target}, {std::nullopt}), std::vector<uint8_t>{1});
        if (expectThrow)
        {
            EXPECT_THROW(batch.flushSparseUnits({target}), std::runtime_error);
        }
        else
        {
            EXPECT_NO_THROW(batch.flushSparseUnits({target}));
            ASSERT_EQ(batch.resize({std::nullopt}, {target}), std::vector<uint8_t>{1});
        }
        batch.removeKvCache(*kvCache);
        kvCache->close();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    };

    // unitTokens=64, maxTotalInputTokens=2: 63 -> 65 crosses 2 partial units (within capacity 2),
    // while 63 -> 129 crosses 3 units (exceeding capacity 2).
    runAdvance(/*maxInputTokens=*/2, /*target=*/65, /*expectThrow=*/false);
    runAdvance(/*maxInputTokens=*/66, /*target=*/129, /*expectThrow=*/true);
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(KvCacheManagerV2SparseOffloadTest, SparseResolveBoundaryValidityAndConfig)
{
    using V = std::vector<int32_t>;
    EXPECT_EQ(sparseResolveSharedBytes(8192, 6144, 1, false), 210000U);
    EXPECT_EQ(sparseResolveSharedBytes(16, 4, 0, false), sparseResolveSharedBytes(16, 4, 0, true));
    EXPECT_EQ(sparseResolveSharedBytes(16, 4, 1, false), sparseResolveSharedBytes(16, 4, 1, true));
    EXPECT_LT(sparseResolveSharedBytes(16, 4, 2, false), sparseResolveSharedBytes(16, 4, 2, true));

    auto makeLayer = [](int id, int sel, int cap, int maxIn, size_t bytes)
    {
        return AttentionLayerConfig{.layerId = id,
            .buffers = {BufferConfig{.role = "index", .size = 4096},
                BufferConfig{.role = "value", .size = bytes, .isSparse = true}},
            .sparseCache = SparseCacheConfig{
                .numSelectedBlocks = sel, .maxCachedUnits = cap, .unitTokens = 64, .maxInputTokens = maxIn}};
    };
    auto makeConfig = [&](std::vector<LayerConfig> layers)
    {
        return KVCacheManagerConfig{.tokensPerBlock = 64,
            .cacheTiers = {GpuCacheTierConfig{16ULL << 20}, HostCacheTierConfig{8ULL << 20}},
            .layers = std::move(layers),
            .hostSparsePoolQuota = 16ULL << 20};
    };
    EXPECT_THROW(makeConfig({makeLayer(0, 4, 16, 1, 64), makeLayer(1, 4, 16, 64, 64)}).validate(), AssertionError);
    EXPECT_NO_THROW(makeConfig({makeLayer(0, 4, 16, 1, 64), makeLayer(1, 4, 16, 64, 0)}).validate());

    if (!initCudaContext())
    {
        GTEST_SKIP() << "No CUDA device available";
    }
    auto const probe = KvCacheIntrospection::sparseResolve({1, 2, 0}, {}, 1, 3, {0}, 1, {1}, {3}, 2, {}, 1, {1, 1, 0});
    EXPECT_EQ(probe.missCount, (V{1}));
    EXPECT_EQ(probe.missTotal, (V{1}));
    EXPECT_EQ(probe.missOrdinal, (V{0}));
    EXPECT_EQ(probe.missSlot, (V{2}));
    EXPECT_EQ(probe.missMask, (V{1}));
    EXPECT_EQ(probe.outSlot, (V{2}));
    EXPECT_EQ(probe.inFlightSlot, (V{0, 1}));
    EXPECT_EQ(probe.validChunks, (V{1, 1, 1}));

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    std::vector<IndexTableSpec> const tables
        = {IndexTableSpec{.buffers = {BufferId{0, "index"}}}, IndexTableSpec{.buffers = {BufferId{0, "value"}}}};
    auto buildBatch = [&](int sel, int cap, int maxIn)
    {
        auto mgr = std::make_shared<KvCacheManager>(makeConfig({makeLayer(0, sel, cap, maxIn, 64)}));
        Batch batch(*mgr, reinterpret_cast<CUstream>(stream), tables, 1, 4);
    };
    if (sparseResolveSharedLimitBytes() >= 210000U)
    {
        EXPECT_NO_THROW(buildBatch(6144, 8192, 1));
    }
    EXPECT_THROW(buildBatch(10240, 12288, 1), std::runtime_error);
    EXPECT_NO_THROW(buildBatch(10240, 12288, 2));
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

} // namespace
