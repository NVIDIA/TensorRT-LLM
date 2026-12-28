// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Compile this consumer against the frozen pre-DISK public header.
#include "legacy_virtual_memory/virtualMemory.h"

#include <gtest/gtest.h>

namespace
{
using namespace tensorrt_llm::runtime;

struct LegacyCreator : CUDAVirtualMemoryChunk::Creator
{
    CUmemGenericAllocationHandle create() override
    {
        return 1;
    }

    void release(CUmemGenericAllocationHandle handle, bool destructing) override
    {
        EXPECT_EQ(handle, 1);
        EXPECT_FALSE(destructing);
    }
};

struct LegacyConfigurator : CUDAVirtualMemoryChunk::Configurator
{
    explicit LegacyConfigurator(int& calls)
        : calls(calls)
    {
    }

    void setup(CUmemGenericAllocationHandle handle) override
    {
        EXPECT_EQ(handle, 1);
    }

    void teardown(CUmemGenericAllocationHandle handle, bool destructing) override
    {
        EXPECT_EQ(handle, 1);
        EXPECT_FALSE(destructing);
        ++calls;
    }

    [[nodiscard]] size_t hostBackupBytes() const noexcept override
    {
        return 17;
    }

    int& calls;
};

TEST(LegacyVirtualMemory, ReleasesOldConfigurator)
{
    CudaVirtualMemoryManager manager;
    int calls = 0;
    CUDAVirtualMemoryChunk::Configurators configurators;
    configurators.push_back(std::make_unique<LegacyConfigurator>(calls));
    CUDAVirtualMemoryChunk chunk(std::make_unique<LegacyCreator>(), std::move(configurators));
    chunk.materialize();
    EXPECT_EQ(chunk.hostBackupBytes(), 17);
    manager.add(1, "legacy", std::move(chunk));
    EXPECT_EQ(manager.releaseWithTag("legacy"), 1);
    EXPECT_EQ(calls, 1);
    manager.remove(1);
}

class LegacyVirtualMemoryAllocator : public testing::TestWithParam<CudaVirtualMemoryAllocator::RestoreMode>
{
};

TEST_P(LegacyVirtualMemoryAllocator, ConstructsAllocatesAndDestroysOldConfiguration)
{
    int devices = 0;
    ASSERT_EQ(cudaGetDeviceCount(&devices), cudaSuccess);
    if (devices == 0)
    {
        GTEST_SKIP() << "CUDA device required";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
    EXPECT_FALSE(static_cast<bool>(getVirtualMemoryAllocator()));
    auto stream = std::make_shared<CudaStream>();
    CudaVirtualMemoryManager manager;
    auto config = std::make_shared<CudaVirtualMemoryAllocator::Configuration>(manager, "legacy", GetParam(), stream);
    std::weak_ptr<CudaVirtualMemoryAllocator::Configuration> lifetime = config;
    {
        CudaVirtualMemoryAllocator allocator(config);
        config.reset();
        EXPECT_FALSE(lifetime.expired());
        EXPECT_TRUE(static_cast<bool>(allocator));
        constexpr size_t size = 4096;
        void* pointer{};
        allocator.allocate(&pointer, size, 0);
        EXPECT_EQ(cudaMemset(pointer, 0x43, size), cudaSuccess);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(manager.releaseWithTag("legacy"), 1);
        EXPECT_EQ(manager.materializeWithTag("legacy"), 1);
        stream->synchronize();
        if (GetParam() != CudaVirtualMemoryAllocator::NONE)
        {
            unsigned char value{};
            EXPECT_EQ(cudaMemcpy(&value, pointer, 1, cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(value, 0x43);
        }
        allocator.deallocate(pointer, size);
    }
    EXPECT_TRUE(lifetime.expired());

    pushVirtualMemoryAllocator("legacy-scope", GetParam(), stream);
    EXPECT_TRUE(static_cast<bool>(getVirtualMemoryAllocator()));
    popVirtualMemoryAllocator();
    EXPECT_FALSE(static_cast<bool>(getVirtualMemoryAllocator()));
}

INSTANTIATE_TEST_SUITE_P(Backends, LegacyVirtualMemoryAllocator,
    testing::Values(
        CudaVirtualMemoryAllocator::NONE, CudaVirtualMemoryAllocator::CPU, CudaVirtualMemoryAllocator::PINNED));
} // namespace
