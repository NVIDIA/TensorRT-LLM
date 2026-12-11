/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include "kvCacheManagerV2TestUtils.h"
#include "kvCacheTransferProfiler.h"
#include "kv_cache_manager_v2/kvCache.h"
#include "kv_cache_manager_v2/kvCacheManager.h"
#include "kv_cache_manager_v2/storageManager.h"
#include "tensorrt_llm/batch_manager/kvCacheTransferManager.h"
#include "tensorrt_llm/common/profiler.h"
#include "tensorrt_llm/common/tllmException.h"
#include "tensorrt_llm/runtime/cudaStream.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace tc = tensorrt_llm::common;
namespace tr = tensorrt_llm::runtime;
namespace legacy = tensorrt_llm::batch_manager::kv_cache_manager;
namespace v2 = tensorrt_llm::batch_manager::kv_cache_manager_v2;

namespace tensorrt_llm::testing
{
class KVCacheTransferManagerTestAccess
{
public:
    static std::size_t transferBytes(
        legacy::KVCacheTransferManager const& manager, std::vector<legacy::KVCacheBlockPool> const& pools, int tokens)
    {
        return manager.computeBlockTransferBytes(pools, tokens);
    }
};
} // namespace tensorrt_llm::testing

namespace
{
struct Observation
{
    std::string name;
    std::string metadata;
    bool inputsEmpty;
};

std::vector<Observation>& observations()
{
    static thread_local std::vector<Observation> values;
    return values;
}

//! Retain KV scope names and requested metadata, ignoring unrelated user scopes.
std::unique_ptr<at::ObserverContext> observe(at::RecordFunction const& record)
{
    if (std::string_view{record.name()}.find("trtllm::kv_cache_") == 0)
    {
        observations().push_back({record.name(), record.inputs().empty() ? "" : record.inputs().front().toStringRef(),
            record.inputs().empty()});
    }
    return nullptr;
}

class CallbackGuard
{
public:
    explicit CallbackGuard(bool inputs = true)
        : mHandle(at::addThreadLocalCallback(
            at::RecordFunctionCallback(observe, nullptr).needsInputs(inputs).scopes({at::RecordScope::USER_SCOPE})))
    {
        observations().clear();
    }

    ~CallbackGuard()
    {
        at::removeCallback(mHandle);
    }

private:
    at::CallbackHandle mHandle;
};

bool hasField(std::string const& metadata, std::string const& field)
{
    auto const position = metadata.find(field);
    if (position == std::string::npos)
    {
        return false;
    }
    auto const end = metadata.find_first_not_of(" \t\r\n", position + field.size());
    return end != std::string::npos && (metadata[end] == ',' || metadata[end] == '}');
}

void expectField(Observation const& value, std::string const& field)
{
    EXPECT_TRUE(hasField(value.metadata, field)) << value.metadata;
}

TEST(KvOffloadProfilerMetadataTest, RequiresCompleteNumericValues)
{
    std::string const metadata{R"({"kv.copy_count":20,"kv.bytes_per_copy":40960,"kv.payload_bytes":81920})"};
    EXPECT_FALSE(hasField(metadata, R"("kv.copy_count":2)"));
    EXPECT_FALSE(hasField(metadata, R"("kv.bytes_per_copy":4096)"));
    EXPECT_FALSE(hasField(metadata, R"("kv.payload_bytes":8192)"));
    EXPECT_TRUE(hasField(metadata, R"("kv.copy_count":20)"));
    EXPECT_TRUE(hasField(metadata, R"("kv.payload_bytes":81920)"));
    EXPECT_TRUE(hasField(R"({"kv.copy_count":2 })", R"("kv.copy_count":2)"));
}

class StreamObservingColdPageCodec : public v2::IKvCacheColdPageCodec
{
public:
    bool configure(v2::PoolGroupDesc const* gpuDescs, v2::PoolGroupIndex numGpuDescs) noexcept override
    {
        return mCodec->configure(gpuDescs, numGpuDescs);
    }

    size_t queryColdPageBytes(v2::LayerGroupId layerGroupId) const noexcept override
    {
        return mCodec->queryColdPageBytes(layerGroupId);
    }

    v2::LayerGroupId getBatchingLayerGroupId(v2::LayerGroupId layerGroupId) const noexcept override
    {
        return mCodec->getBatchingLayerGroupId(layerGroupId);
    }

    v2::PageIndexLocation queryPageIndexLocation(v2::LayerGroupId layerGroupId) const noexcept override
    {
        return mCodec->queryPageIndexLocation(layerGroupId);
    }

    bool encode(v2::LayerGroupId layerGroupId, void* dstBasePtr, v2::PageIndexPair const* pageIndices,
        size_t numBasePages, cudaStream_t stream) noexcept override
    {
        observeStream(stream);
        return mCodec->encode(layerGroupId, dstBasePtr, pageIndices, numBasePages, stream);
    }

    bool decode(v2::LayerGroupId layerGroupId, void const* srcBasePtr, v2::PageIndexPair const* pageIndices,
        size_t numBasePages, cudaStream_t stream) noexcept override
    {
        observeStream(stream);
        return mCodec->decode(layerGroupId, srcBasePtr, pageIndices, numBasePages, stream);
    }

    std::vector<unsigned long long> streamIds;

private:
    void observeStream(cudaStream_t stream)
    {
        unsigned long long streamId{};
        EXPECT_EQ(cudaStreamGetId(stream, &streamId), cudaSuccess);
        streamIds.push_back(streamId);
    }

    std::unique_ptr<v2::IKvCacheColdPageCodec> mCodec{v2::createDefaultKvCacheColdPageCodec()};
};

class KvOffloadProfilerTest : public ::testing::Test
{
protected:
    //! Require a CUDA device and startup-selected KV probes for positive observation cases.
    void SetUp() override
    {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        {
            GTEST_SKIP() << "CUDA device required for actual native transfer boundaries";
        }
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        if (std::getenv("TLLM_PROFILE_CUSTOM_REGIONS") == nullptr)
        {
#if defined(_WIN32)
            ASSERT_EQ(_putenv_s("TLLM_PROFILE_CUSTOM_REGIONS", "kv"), 0);
#else
            ASSERT_EQ(setenv("TLLM_PROFILE_CUSTOM_REGIONS", "kv", 1), 0);
#endif
        }
        ASSERT_FALSE(tc::initializeProfilerRegions().has_value());
        if (!tc::customRegionEnabled(tc::ProfilerRegion::kKv))
        {
            GTEST_SKIP() << "Positive observation cases require kv selection at process startup";
        }
    }
};

std::string kvTransferMetadata(cudaStream_t stream)
{
    using namespace tensorrt_llm::batch_manager::detail;
    tc::ProfilerMetadata metadata{"trtllm::kv_cache_offload"};
    addKvTransferMetadata(metadata, KvTransferOperation::kOffload, KvManagerVersion::kV1, 64, 2, stream);
    return std::move(metadata).take();
}

TEST_F(KvOffloadProfilerTest, FailedStreamIdQueryLeavesRuntimeErrorClean)
{
    // Global capture makes the legacy stream implicitly depend on this blocking stream.
    tr::CudaStream blockingStream{static_cast<unsigned int>(cudaStreamDefault)};
    ASSERT_EQ(cudaStreamBeginCapture(blockingStream.get(), cudaStreamCaptureModeGlobal), cudaSuccess);
    for (auto const stream : {cudaStreamLegacy, blockingStream.get()})
    {
        auto const fields = kvTransferMetadata(stream);
        EXPECT_TRUE(hasField(fields, R"("kv.payload_bytes":128)"));
        EXPECT_EQ(fields.find("kv.cuda_stream_id"), std::string::npos);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    cudaGraph_t graph{};
    ASSERT_EQ(cudaStreamEndCapture(blockingStream.get(), &graph), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);

    unsigned long long streamId{};
    ASSERT_EQ(cudaStreamGetId(cudaStreamLegacy, &streamId), cudaSuccess);
    EXPECT_TRUE(hasField(kvTransferMetadata(cudaStreamLegacy), "\"kv.cuda_stream_id\":" + std::to_string(streamId)));
}

TEST_F(KvOffloadProfilerTest, StreamIdQueryPreservesPendingWorkloadError)
{
    tr::CudaStream stream;
    ASSERT_EQ(cudaEventRecord(nullptr, stream.get()), cudaErrorInvalidResourceHandle);
    EXPECT_EQ(kvTransferMetadata(stream.get()).find("kv.cuda_stream_id"), std::string::npos);
    EXPECT_EQ(cudaGetLastError(), cudaErrorInvalidResourceHandle);
}

class V2KvOffloadProfilerTest : public KvOffloadProfilerTest, public ::testing::WithParamInterface<bool>
{
};

//! Evict and restore two pages, checking pool contents, submission streams, and requested device-payload metadata.
//! Optional sparse pools contribute encoded storage bytes but must not inflate device payload counts.
void expectV2RoundTrip(v2::CacheTier coldTier, bool inputs, bool selected, bool mixedPools = false)
{
    constexpr size_t kDevicePageBytes = 4096;
    constexpr size_t kSparsePageBytes = 8192;
    auto config = v2::test::makeConfig();
    if (mixedPools)
    {
        auto& layer = std::get<v2::AttentionLayerConfig>(config.layers[0]);
        v2::BufferConfig sparseBuffer{"sparse", kSparsePageBytes, std::nullopt};
        sparseBuffer.isSparse = true;
        layer.buffers.push_back(std::move(sparseBuffer));
    }
    switch (coldTier)
    {
    case v2::CacheTier::HOST_MEM: config.cacheTiers.emplace_back(v2::HostCacheTierConfig{4 << 20}); break;
    case v2::CacheTier::GPU_MEM: config.cacheTiers.emplace_back(v2::GpuCacheTierConfig{4 << 20}); break;
    case v2::CacheTier::DISK: config.cacheTiers.emplace_back(v2::DiskCacheTierConfig{4 << 20, "/tmp"}); break;
    }

    auto codec = std::make_unique<StreamObservingColdPageCodec>();
    auto* observedCodec = codec.get();
    auto manager = std::make_shared<v2::KvCacheManager>(config, nullptr, std::move(codec));
    auto stream = std::make_shared<tr::CudaStream>();
    auto& storage = manager->storage();
    auto const lifeCycle = manager->getLayerGroupId(v2::LayerId{0});
    auto const hotGroup = storage.getPoolGroupIndex(v2::kHotLevel, lifeCycle);
    auto const coldLevel = v2::CacheLevel{1};
    auto const coldGroup = storage.getPoolGroupIndex(coldLevel, lifeCycle);
    auto const coldBytes = storage.slotSize(coldLevel, coldGroup).at(v2::PoolIndex{0});
    auto const& hotSizes = storage.slotSize(v2::kHotLevel, hotGroup);
    ASSERT_EQ(storage.cacheTier(v2::kHotLevel), v2::CacheTier::GPU_MEM);
    ASSERT_EQ(hotSizes.size(), v2::PoolIndex{mixedPools ? 2 : 1});
    int devicePools = 0;
    int hostPools = 0;
    for (v2::PoolIndex pool{0}; pool < hotSizes.size(); ++pool)
    {
        auto const medium = storage.poolMedium(v2::kHotLevel, hotGroup, pool);
        if (medium == v2::CacheTier::GPU_MEM)
        {
            ++devicePools;
            EXPECT_EQ(hotSizes.at(pool), kDevicePageBytes);
        }
        else
        {
            ASSERT_EQ(medium, v2::CacheTier::HOST_MEM);
            ++hostPools;
            EXPECT_EQ(hotSizes.at(pool), kSparsePageBytes);
        }
    }
    ASSERT_EQ(devicePools, 1);
    ASSERT_EQ(hostPools, mixedPools ? 1 : 0);
    ASSERT_EQ(coldBytes, kDevicePageBytes + (mixedPools ? kSparsePageBytes : 0));
    if (mixedPools)
    {
        ASSERT_GT(coldBytes, kDevicePageBytes);
    }
    std::vector<v2::TokenIdExt> tokens;
    for (int index = 0; index < 8; ++index)
    {
        tokens.emplace_back(v2::TokenId{index});
    }
    v2::TokenSpan const span{tokens.data(), static_cast<int>(tokens.size())};
    auto source = manager->createKvCache({}, {}, 1);
    ASSERT_TRUE(source->resume(stream->get()));
    ASSERT_TRUE(source->resize(8));
    for (int page = 0; page < 2; ++page)
    {
        auto const slot = v2::SlotId{source->getBasePageIndices(lifeCycle)[page]};
        for (v2::PoolIndex pool{0}; pool < hotSizes.size(); ++pool)
        {
            auto const address = std::get<v2::MemAddress>(storage.slotAddress(v2::kHotLevel, hotGroup, slot, pool));
            int const pattern = 0x5A + pool.value();
            if (storage.poolMedium(v2::kHotLevel, hotGroup, pool) == v2::CacheTier::HOST_MEM)
            {
                std::memset(reinterpret_cast<void*>(address), pattern, hotSizes.at(pool));
            }
            else
            {
                ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(address), pattern, hotSizes.at(pool), stream->get()),
                    cudaSuccess);
            }
        }
    }
    source->commit(span);
    source->close();
    CallbackGuard callback(inputs);
    v2::TypedVec<v2::PoolGroupIndex, v2::SlotCount> goals(storage.numPoolGroups(v2::kHotLevel), 0);
    goals[hotGroup] = storage.getStatistics(v2::kHotLevel, hotGroup).total;
    storage.prepareFreeSlots(v2::kHotLevel, goals);
    ASSERT_EQ(storage.getStatistics(coldLevel, coldGroup).evictable, 2);
    // Repeating the satisfied requirement must not submit another migration.
    storage.prepareFreeSlots(v2::kHotLevel, goals);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    // Allocation waits for all host-backed slots to finish their background fill.
    auto hotSlots = storage.newSlotsForPoolGroup(v2::kHotLevel, hotGroup, goals[hotGroup]);
    // Overwrite recycled hot memory so a missing restore cannot reuse the original bytes.
    for (v2::PoolIndex pool{0}; pool < hotSizes.size(); ++pool)
    {
        auto const base = std::get<v2::MemAddress>(storage.slotAddress(v2::kHotLevel, hotGroup, v2::SlotId{0}, pool));
        size_t const bytes = hotSizes.at(pool) * v2::slotCountToSizeT(goals[hotGroup]);
        if (storage.poolMedium(v2::kHotLevel, hotGroup, pool) == v2::CacheTier::HOST_MEM)
        {
            std::memset(reinterpret_cast<void*>(base), 0, bytes);
        }
        else
        {
            ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(base), 0, bytes, stream->get()), cudaSuccess);
        }
    }
    stream->synchronize();
    for (auto& slot : hotSlots)
    {
        storage.releaseSlot(lifeCycle, v2::kHotLevel, std::move(slot));
    }
    auto restored = manager->createKvCache({}, span, 2);
    ASSERT_EQ(restored->numCommittedTokens(), 8);
    // Drive StorageManager::prefetch through the public cache API, including a no-work repeat.
    ASSERT_TRUE(restored->prefetch(v2::kHotLevel));
    ASSERT_TRUE(restored->prefetch(v2::kHotLevel));
    ASSERT_TRUE(restored->resume(stream->get()));
    stream->synchronize();
    for (int page = 0; page < 2; ++page)
    {
        auto const slot = v2::SlotId{restored->getBasePageIndices(lifeCycle)[page]};
        for (v2::PoolIndex pool{0}; pool < hotSizes.size(); ++pool)
        {
            auto const address = std::get<v2::MemAddress>(storage.slotAddress(v2::kHotLevel, hotGroup, slot, pool));
            std::vector<unsigned char> bytes(hotSizes.at(pool));
            ASSERT_EQ(cudaMemcpy(bytes.data(), reinterpret_cast<void const*>(address), bytes.size(), cudaMemcpyDefault),
                cudaSuccess);
            int const pattern = 0x5A + pool.value();
            EXPECT_TRUE(std::all_of(bytes.begin(), bytes.end(), [pattern](auto byte) { return byte == pattern; }));
        }
    }
    if (!selected || coldTier != v2::CacheTier::HOST_MEM)
    {
        EXPECT_TRUE(observations().empty());
        restored->close();
        manager->shutdown();
        return;
    }
    ASSERT_EQ(observations().size(), 2);
    ASSERT_EQ(observedCodec->streamIds.size(), observations().size());
    EXPECT_EQ(observations()[0].name, "trtllm::kv_cache_offload");
    EXPECT_EQ(observations()[1].name, "trtllm::kv_cache_onboard");
    for (size_t index = 0; index < observations().size(); ++index)
    {
        auto const& value = observations()[index];
        if (!inputs)
        {
            EXPECT_TRUE(value.inputsEmpty);
            continue;
        }
        expectField(value, index == 0 ? "\"kv.operation\":\"offload\"" : "\"kv.operation\":\"onboard\"");
        expectField(value, index == 0 ? "\"kv.source_tier\":\"gpu\"" : "\"kv.source_tier\":\"host\"");
        expectField(value, index == 0 ? "\"kv.destination_tier\":\"host\"" : "\"kv.destination_tier\":\"gpu\"");
        expectField(value, "\"kv.manager_version\":\"v2\"");
        expectField(value, "\"kv.copy_count\":2");
        expectField(value, "\"kv.bytes_per_copy\":" + std::to_string(kDevicePageBytes));
        expectField(value, "\"kv.payload_bytes\":" + std::to_string(2 * kDevicePageBytes));
        std::string const streamField = "\"kv.cuda_stream_id\":";
        auto const fieldPosition = value.metadata.find(streamField);
        ASSERT_NE(fieldPosition, std::string::npos) << value.metadata;
        auto const valuePosition = fieldPosition + streamField.size();
        EXPECT_EQ(
            value.metadata.substr(valuePosition, value.metadata.find_first_of(",}", valuePosition) - valuePosition),
            std::to_string(observedCodec->streamIds[index]));
    }
    restored->close();
    manager->shutdown();
}

//! Check V2 host offload and restore metadata with both callback-input modes and a real round trip.
TEST_P(V2KvOffloadProfilerTest, ProductionEvictionAndOnboardingPreservePayload)
{
    expectV2RoundTrip(v2::CacheTier::HOST_MEM, GetParam(), true);
}

//! Verify mixed GPU and sparse host pools preserve data while only GPU bytes appear in payload fields.
TEST_P(V2KvOffloadProfilerTest, MixedPoolsReportOnlyDevicePayload)
{
    expectV2RoundTrip(v2::CacheTier::HOST_MEM, GetParam(), true, true);
}

INSTANTIATE_TEST_SUITE_P(CallbackInputs, V2KvOffloadProfilerTest, ::testing::Bool());

class V2OtherTierProfilerTest : public KvOffloadProfilerTest, public ::testing::WithParamInterface<v2::CacheTier>
{
};

//! Verify GPU and disk cold tiers preserve bytes without emitting host offload/restore events.
TEST_P(V2OtherTierProfilerTest, ProductionMigrationDoesNotMislabelOtherTiersOrEmptyWork)
{
    expectV2RoundTrip(GetParam(), true, true);
}

INSTANTIATE_TEST_SUITE_P(
    ColdTier, V2OtherTierProfilerTest, ::testing::Values(v2::CacheTier::GPU_MEM, v2::CacheTier::DISK));

//! Select the disabled region before the child process first consults the profiler.
void runDisabledRoundTrip(void (*roundTrip)())
{
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
#if defined(_WIN32)
    ASSERT_EQ(_putenv_s("TLLM_PROFILE_CUSTOM_REGIONS", "none"), 0);
#else
    ASSERT_EQ(setenv("TLLM_PROFILE_CUSTOM_REGIONS", "none", 1), 0);
#endif
    ASSERT_FALSE(tc::initializeProfilerRegions().has_value());
    ASSERT_FALSE(tc::customRegionEnabled(tc::ProfilerRegion::kKv));
    roundTrip();
}

void expectDisabledRoundTrip(void (*roundTrip)())
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
    {
        GTEST_SKIP() << "CUDA device required";
    }
    // Re-exec so neither the CUDA context nor the cached profiler selection is inherited.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            runDisabledRoundTrip(roundTrip);
            std::_Exit(::testing::Test::HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
        },
        ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

//! Verify disabling probes preserves the production V2 host round trip without emitting events.
TEST(KvOffloadDisabledTest, V2ProductionRoundTripPreservesPayload)
{
    expectDisabledRoundTrip([] { expectV2RoundTrip(v2::CacheTier::HOST_MEM, true, false); });
}

class LegacyKvOffloadProfilerTest
    : public KvOffloadProfilerTest,
      public ::testing::WithParamInterface<std::tuple<bool, bool, int, int, tensorrt_llm::DataType>>
{
};

TEST_F(KvOffloadProfilerTest, LegacySizeRequiresAPositiveBlockDimension)
{
    tr::BufferManager buffers(std::make_shared<tr::CudaStream>());
    legacy::KVCacheTransferManager manager(buffers);
    auto layersOnly = tr::ITensor::makeShape({2});
    // Unused dimension slots are not part of a tensor's shape.
    layersOnly.d[1] = 1;
    for (auto const& shape : {layersOnly, tr::ITensor::makeShape({2, 0})})
    {
        legacy::KVCacheBlockPool pool(2, 2, 1, 4, 8, tr::BufferManager::cpu(shape, tensorrt_llm::DataType::kFLOAT));
        pool.layerFirstLayout = true;
        EXPECT_EQ(tensorrt_llm::testing::KVCacheTransferManagerTestAccess::transferBytes(manager, {pool}, 0), 0U);
    }
}

TEST_F(KvOffloadProfilerTest, LegacyMissingPoolPreservesCopyError)
{
    tr::BufferManager buffers(std::make_shared<tr::CudaStream>());
    legacy::KVCacheTransferManager manager(buffers);
    legacy::KVCacheBlockPool pool(
        1, 2, 1, 4, 8, buffers.gpu(tr::ITensor::makeShape({1, 1, 2, 32}), tensorrt_llm::DataType::kFLOAT));
    auto primary = std::make_shared<legacy::KVCacheBlock>(11, tensorrt_llm::kernels::KVCacheIndex(0));
    auto secondary = std::make_shared<legacy::KVCacheBlock>(12, tensorrt_llm::kernels::KVCacheIndex(0, true));
    auto expectSliceError = [](auto copy)
    {
        try
        {
            copy();
            FAIL() << "Expected the copy to reject the missing secondary pool";
        }
        catch (tc::TllmException const& error)
        {
            EXPECT_NE(std::string_view{error.what()}.find("Assertion failed: tensor"), std::string_view::npos)
                << error.what();
        }
    };
    auto offload = [&] { manager.offload(primary, secondary, {pool}, 0); };
    expectSliceError(offload);
    CallbackGuard callback;
    expectSliceError(offload);
    expectSliceError([&] { manager.onboard(secondary, primary, {pool}, 0); });
    EXPECT_TRUE(observations().empty());
}

//! Check copied and restored byte ranges plus optional metadata across V1 layout and dtype branches.
void expectLegacyRoundTrip(
    bool layerFirst, bool scales, int tokens, int expectedBytes, tensorrt_llm::DataType dtype, bool selected)
{
    auto stream = std::make_shared<tr::CudaStream>();
    tr::BufferManager buffers(stream);
    tr::ITensor::SharedPtr primary = buffers.gpu(tr::ITensor::makeShape({2, 2, 2, 32}), dtype);
    tr::ITensor::SharedPtr secondary = tr::BufferManager::pinned(
        layerFirst ? tr::ITensor::makeShape({2, 3, 2, 32}) : tr::ITensor::makeShape({3, 2, 2, 32}), dtype);
    legacy::KVCacheBlockPool pool(2, 2, 1, 4, 8, primary, secondary, scales);
    pool.layerFirstLayout = layerFirst;
    legacy::KVCacheTransferManager manager(buffers);
    EXPECT_EQ(tensorrt_llm::testing::KVCacheTransferManagerTestAccess::transferBytes(manager, {pool}, tokens),
        static_cast<std::size_t>(expectedBytes));
    auto src = std::make_shared<legacy::KVCacheBlock>(11, tensorrt_llm::kernels::KVCacheIndex(1));
    auto dst = std::make_shared<legacy::KVCacheBlock>(12, tensorrt_llm::kernels::KVCacheIndex(2, true));
    ASSERT_EQ(cudaMemset(primary->data(), 0x5A, primary->getSizeInBytes()), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::memset(secondary->data(), 0, secondary->getSizeInBytes());
    CallbackGuard callback;
    manager.offload(src, dst, {pool}, tokens);
    manager.syncTransfers();
    stream->synchronize();
    bool const packed = dtype == tensorrt_llm::DataType::kINT4 || dtype == tensorrt_llm::DataType::kFP4;
    std::size_t const blockBytes = packed ? 64 : 512;
    std::size_t const layerBytes = packed ? 32 : 256;
    bool const partial = !layerFirst && !scales && !packed && tokens == 3;
    //! Identify offsets written by the partial-copy kernel within each KV block.
    auto payloadAt = [&](std::size_t offset) { return !partial || offset % 128 < 48; };
    auto const* hostBytes = static_cast<unsigned char const*>(secondary->data());
    for (std::size_t index = 0; index < secondary->getSizeInBytes(); ++index)
    {
        bool const copied = layerFirst
            ? (index >= 2 * layerBytes && index < 3 * layerBytes) || (index >= 5 * layerBytes && index < 6 * layerBytes)
            : index >= 2 * blockBytes && index < 3 * blockBytes && payloadAt(index - 2 * blockBytes);
        EXPECT_EQ(hostBytes[index], copied ? 0x5A : 0) << "host byte " << index;
    }
    ASSERT_EQ(observations().size(), selected ? 1U : 0U);
    ASSERT_EQ(cudaMemset(primary->data(), 0, primary->getSizeInBytes()), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    manager.onboard(dst, src, {pool}, tokens);
    manager.syncTransfers();
    stream->synchronize();
    auto const stats = manager.getAndResetTransferStats();
    EXPECT_EQ(stats.offloadBytes, static_cast<std::size_t>(expectedBytes));
    EXPECT_EQ(stats.onboardBytes, static_cast<std::size_t>(expectedBytes));
    ASSERT_EQ(observations().size(), selected ? 2U : 0U);
    for (std::size_t index = 0; index < observations().size(); ++index)
    {
        bool const offload = index == 0;
        auto const& value = observations()[index];
        SCOPED_TRACE(value.name);
        EXPECT_EQ(value.name, offload ? "trtllm::kv_cache_offload" : "trtllm::kv_cache_onboard");
        expectField(value, offload ? "\"kv.operation\":\"offload\"" : "\"kv.operation\":\"onboard\"");
        expectField(value, offload ? "\"kv.source_tier\":\"gpu\"" : "\"kv.source_tier\":\"host\"");
        expectField(value, offload ? "\"kv.destination_tier\":\"host\"" : "\"kv.destination_tier\":\"gpu\"");
        expectField(value, offload ? "\"kv.source_block_id\":11" : "\"kv.source_block_id\":12");
        expectField(value, offload ? "\"kv.destination_block_id\":12" : "\"kv.destination_block_id\":11");
        expectField(value, offload ? "\"kv.source_block_index\":1" : "\"kv.source_block_index\":2");
        expectField(value, offload ? "\"kv.destination_block_index\":2" : "\"kv.destination_block_index\":1");
        expectField(value, "\"kv.manager_version\":\"v1\"");
        expectField(value, "\"kv.pool_index\":0");
        expectField(value, "\"kv.num_layers\":2");
        expectField(value, "\"kv.tokens_per_block\":8");
        expectField(value, "\"kv.requested_tokens\":" + std::to_string(tokens));
        expectField(value, "\"kv.copied_tokens\":" + std::to_string(partial ? tokens : 8));
        expectField(value, "\"kv.copy_count\":1");
        expectField(value, "\"kv.bytes_per_copy\":" + std::to_string(expectedBytes));
        expectField(value, "\"kv.payload_bytes\":" + std::to_string(expectedBytes));
    }
    auto check = tr::BufferManager::pinned(primary->getSizeInBytes());
    ASSERT_EQ(cudaMemcpy(check->data(), primary->data(), check->getSizeInBytes(), cudaMemcpyDeviceToHost), cudaSuccess);
    auto const* restored = static_cast<unsigned char const*>(check->data());
    for (std::size_t index = 0; index < check->getSizeInBytes(); ++index)
    {
        bool const copied = layerFirst
            ? (index >= layerBytes && index < 2 * layerBytes) || (index >= 3 * layerBytes && index < 4 * layerBytes)
            : index >= blockBytes && index < 2 * blockBytes && payloadAt(index - blockBytes);
        EXPECT_EQ(restored[index], copied ? 0x5A : 0) << "restored byte " << index;
    }
}

//! Compare V1 payload bytes to the actual full or partial copy for each tested layout and dtype.
TEST_P(LegacyKvOffloadProfilerTest, ReportsActualPoolPayloadAndPreservesRoundTrip)
{
    auto const [layerFirst, scales, tokens, expectedBytes, dtype] = GetParam();
    expectLegacyRoundTrip(layerFirst, scales, tokens, expectedBytes, dtype, true);
}

//! Verify disabling probes preserves a V1 partial-copy round trip without emitting events.
TEST(KvOffloadDisabledTest, LegacyProductionRoundTripPreservesPayload)
{
    expectDisabledRoundTrip([] { expectLegacyRoundTrip(false, false, 3, 192, tensorrt_llm::DataType::kFLOAT, false); });
}

//! Verify an intra-device V1 reuse copy does not emit host offload or restore events.
TEST_F(KvOffloadProfilerTest, LegacyDeviceReuseIsNotOffload)
{
    auto stream = std::make_shared<tr::CudaStream>();
    tr::BufferManager buffers(stream);
    tr::ITensor::SharedPtr primary = buffers.gpu(tr::ITensor::makeShape({2, 2, 2, 32}), tensorrt_llm::DataType::kFLOAT);
    legacy::KVCacheBlockPool pool(2, 2, 1, 4, 8, primary);
    legacy::KVCacheTransferManager manager(buffers);
    auto src = std::make_shared<legacy::KVCacheBlock>(11, tensorrt_llm::kernels::KVCacheIndex(0));
    auto dst = std::make_shared<legacy::KVCacheBlock>(12, tensorrt_llm::kernels::KVCacheIndex(1));
    CallbackGuard callback;
    manager.onboard(src, dst, {pool}, 3);
    manager.syncTransfers();
    stream->synchronize();
    EXPECT_EQ(manager.getAndResetTransferStats().intraDeviceCopyBytes, 192U);
    EXPECT_TRUE(observations().empty());
}

INSTANTIATE_TEST_SUITE_P(PayloadPaths, LegacyKvOffloadProfilerTest,
    ::testing::Values(std::tuple{false, false, 0, 512, tensorrt_llm::DataType::kFLOAT},
        std::tuple{false, false, 8, 512, tensorrt_llm::DataType::kFLOAT},
        std::tuple{false, false, 3, 192, tensorrt_llm::DataType::kFLOAT},
        std::tuple{false, true, 3, 512, tensorrt_llm::DataType::kFLOAT},
        std::tuple{true, false, 3, 512, tensorrt_llm::DataType::kFLOAT},
        std::tuple{false, false, 3, 64, tensorrt_llm::DataType::kINT4},
        std::tuple{false, false, 3, 64, tensorrt_llm::DataType::kFP4}));
} // namespace
