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
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCache.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/kvCacheManager.h"
#include "tensorrt_llm/batch_manager/kv_cache_manager_v2/sparseCacheKernels.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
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

void runMergeVerifyColdCaptureChecks()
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

TEST(KvCacheManagerV2SparseOffloadTest, MergeVerifyColdCaptureRequiresOptInAboveDefaultSmem)
{
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount <= 0)
    {
        GTEST_SKIP() << "No CUDA device available";
    }
#if !defined(_WIN32)
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            runMergeVerifyColdCaptureChecks();
            std::exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0), "");
#else
    runMergeVerifyColdCaptureChecks();
#endif
}

TEST(KvCacheManagerV2SparseOffloadTest, FetchResolvedPagesSkipsOutIndicesAndUsesPreparedResolve)
{
    if (!initCudaContext())
    {
        GTEST_SKIP() << "No CUDA device available";
    }

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto const cuStream = reinterpret_cast<CUstream>(stream);

    constexpr int kTokensPerBlock = 64;
    constexpr int kUnitTokens = 32;
    constexpr int kSelectedBlocks = 4;
    constexpr int kQueriesPerReq = 2;
    constexpr int kSelectionWidth = kSelectedBlocks * kQueriesPerReq;
    constexpr int kMaxInFlightTokens = 64;
    constexpr size_t kBufferBytes = 256;

    KVCacheManagerConfig config;
    config.tokensPerBlock = kTokensPerBlock;
    config.sparseMaxInFlightTokens = kMaxInFlightTokens;
    config.sparseQueriesPerRequest = kQueriesPerReq;
    config.hostSparsePoolQuota = 16ULL << 20;
    config.cacheTiers.emplace_back(GpuCacheTierConfig{16ULL << 20});
    config.cacheTiers.emplace_back(HostCacheTierConfig{8ULL << 20});

    for (int layerId : {0, 1})
    {
        config.layers.emplace_back(AttentionLayerConfig{
            .layerId = layerId,
            .buffers = {BufferConfig{.role = "index", .size = 4096, .isSparse = false},
                BufferConfig{.role = "value", .size = kBufferBytes, .isSparse = true}},
            .sparseCache = SparseCacheConfig{.numSelectedBlocks = kSelectedBlocks,
                .maxCachedUnits = 16,
                .unitTokens = kUnitTokens,
                .selectionId = 0,
                .includePartialUnits = false,
                .wideProbe = true},
        });
    }

    auto manager = std::make_shared<KvCacheManager>(std::move(config));
    auto kvCache = manager->createKvCache();
    ASSERT_TRUE(kvCache->resume(cuStream));
    ASSERT_TRUE(kvCache->resize(256, 192));

    // Seed each layer's sparse host pages with distinct byte patterns.
    std::vector<BufferId> const layer0Buffers = {BufferId{0, "value"}};
    std::vector<BufferId> const layer1Buffers = {BufferId{1, "value"}};
    LifeCycleId const lcId = manager->getLayerGroupId(0);
    auto const basePages = kvCache->getBasePageIndices(lcId, BeamIndex{0});
    ASSERT_GE(basePages.len, 3);
    int const unitsPerPage = manager->sparseCacheUnitsPerPage(lcId);
    size_t const unitBytes = kBufferBytes / static_cast<size_t>(unitsPerPage);
    for (int layerId : {0, 1})
    {
        auto const poolBase = manager->getMemPoolBaseAddress(layerId, "value");
        auto const conv = manager->getPageIndexConverter(layerId, "value");
        int const stride = manager->getPageStride(layerId, "value");
        for (int b = 0; b < 3; ++b)
        {
            int const pageIdx = conv(basePages.ptr[b]).at(0);
            auto* pagePtr = reinterpret_cast<uint8_t*>(poolBase + static_cast<size_t>(pageIdx) * stride);
            for (int u = 0; u < unitsPerPage; ++u)
            {
                auto const tag = static_cast<uint8_t>(0x10 * (layerId + 1) + b * unitsPerPage + u);
                std::memset(pagePtr + static_cast<size_t>(u) * unitBytes, tag, unitBytes);
            }
        }
    }

    std::vector<IndexTableSpec> const tables = {
        IndexTableSpec{.buffers = {BufferId{0, "index"}, BufferId{1, "index"}}},
        IndexTableSpec{.buffers = {BufferId{0, "value"}, BufferId{1, "value"}}},
    };
    Batch batch(*manager, cuStream, tables, 1, 8);
    batch.addKvCache(*kvCache);
    batch.publish();
    batch.waitPublished();

    int const maxInFlightUnits = manager->sparseCacheMaxInFlightUnits(lcId);
    ASSERT_GT(maxInFlightUnits, 1);

    constexpr int32_t kSentinel = 0x55555555;
    DevI32 dSelected({0, 3, 5, -1, 3, 1, -1, -1});
    DevI32 dWriteOut(std::vector<int32_t>(static_cast<size_t>(maxInFlightUnits), kSentinel));
    DevI32 dOut0(std::vector<int32_t>(kSelectionWidth, kSentinel));
    DevI32 dOut1(std::vector<int32_t>(kSelectionWidth, kSentinel));

    // Capture and replay prepared write-index + resolve + leader/follower fetches in a CUDA graph.
    captureAndReplay(stream,
        [&]()
        {
            batch.prepareSparseWriteIndices(layer0Buffers, maxInFlightUnits, dWriteOut.ptr, cuStream);
            batch.resolveSparseSelection(layer0Buffers, dSelected.ptr, kSelectionWidth, cuStream);
            batch.fetchResolvedPages(layer0Buffers, dSelected.ptr, kSelectionWidth, dOut0.ptr, cuStream, true);
            batch.fetchResolvedPages(layer1Buffers, dSelected.ptr, kSelectionWidth, dOut1.ptr, cuStream, false);
        });

    auto const out0 = dOut0.host();
    auto const out1 = dOut1.host();
    EXPECT_NE(out0[0], kSentinel);
    EXPECT_NE(out0[0], kBadPageIndex.value());
    EXPECT_EQ(out0[1], out0[4]); // Duplicate ordinal resolves to the same cell.
    EXPECT_EQ(out0[3], kBadPageIndex.value());
    EXPECT_EQ(out1, std::vector<int32_t>(kSelectionWidth, kSentinel));

    // Verify layer 1's arena cells received the exact host bytes despite skipping out-index scatter.
    auto const arenaBase0 = batch.getSparseCacheBaseAddress(0, "value");
    auto const arenaBase1 = batch.getSparseCacheBaseAddress(1, "value");
    int32_t const layerStrideUnits = manager->sparseCacheMaxUnits(lcId);
    std::vector<uint8_t> cellBytes0(unitBytes, 0);
    std::vector<uint8_t> cellBytes1(unitBytes, 0);
    for (auto [slotIdx, ord] : std::vector<std::pair<int, int>>{{0, 0}, {1, 3}, {2, 5}, {5, 1}})
    {
        int32_t const expandedIdx0 = out0[static_cast<size_t>(slotIdx)];
        int32_t const expandedIdx1 = expandedIdx0 + layerStrideUnits;
        ASSERT_GE(expandedIdx0, 0);
        ASSERT_EQ(cudaMemcpy(cellBytes0.data(),
                      reinterpret_cast<void const*>(arenaBase0 + static_cast<size_t>(expandedIdx0) * unitBytes),
                      unitBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpy(cellBytes1.data(),
                      reinterpret_cast<void const*>(arenaBase1 + static_cast<size_t>(expandedIdx1) * unitBytes),
                      unitBytes, cudaMemcpyDeviceToHost),
            cudaSuccess);
        EXPECT_EQ(cellBytes0, std::vector<uint8_t>(unitBytes, static_cast<uint8_t>(0x10 + ord)));
        EXPECT_EQ(cellBytes1, std::vector<uint8_t>(unitBytes, static_cast<uint8_t>(0x20 + ord)));
    }

    // Confirm layer 1's actual output indices match the constant arena displacement.
    batch.fetchResolvedPages(layer1Buffers, dSelected.ptr, kSelectionWidth, dOut1.ptr, cuStream, true);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    auto const out1Written = dOut1.host();
    for (int slotIdx : {0, 1, 2, 4, 5})
    {
        EXPECT_EQ(out1Written[static_cast<size_t>(slotIdx)], out0[static_cast<size_t>(slotIdx)] + layerStrideUnits);
    }
    EXPECT_EQ(out1Written[3], kBadPageIndex.value());

    // Null output is allowed only when writeOutIndices is false.
    EXPECT_NO_THROW(batch.fetchResolvedPages(layer1Buffers, dSelected.ptr, kSelectionWidth, nullptr, cuStream, false));
    EXPECT_THROW(batch.fetchResolvedPages(layer1Buffers, dSelected.ptr, kSelectionWidth, nullptr, cuStream, true),
        std::runtime_error);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    batch.removeKvCache(*kvCache);
    kvCache->close();
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(KvCacheManagerV2SparseOffloadTest, PrepareSparseResolveLaunchMatchesCheckedBytes)
{
    if (!initCudaContext())
    {
        GTEST_SKIP() << "No CUDA device available";
    }

    for (bool wideProbe : {false, true})
    {
        int32_t const maxEntries = sparseResolveMaxCacheEntries(2048, 2, wideProbe);
        ASSERT_GT(maxEntries, 2050);
        int32_t const entries = std::min(maxEntries, 4096);
        size_t const expectedBytes = checkedSparseResolveSharedBytes(entries, 2048, 2, wideProbe);
        auto const plan = prepareSparseResolveLaunch(entries, 2048, 2, wideProbe);
        EXPECT_GT(plan.tableSize, 0);
        EXPECT_EQ(plan.sharedBytes, expectedBytes);
        EXPECT_TRUE(plan.threads == 256 || plan.threads == 512);
    }
}

} // namespace
