/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.  All rights reserved.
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

#ifndef TOP_LEVEL_DIR
#error "Define TOP_LEVEL_DIR"
#endif

#include "tensorrt_llm/common/tllmDataType.h"
#include "tensorrt_llm/runtime/bufferManager.h"
#include "tensorrt_llm/runtime/iBuffer.h"
#include "tensorrt_llm/runtime/iTensor.h"
#include "tensorrt_llm/runtime/utils/numpyUtils.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>

using namespace tensorrt_llm::runtime;
namespace tc = tensorrt_llm::common;
namespace fs = std::filesystem;

class UtilsTest : public ::testing::Test // NOLINT(cppcoreguidelines-pro-type-member-init)
{
protected:
    void SetUp() override
    {
        mDeviceCount = tc::getDeviceCount();
        if (mDeviceCount == 0)
            GTEST_SKIP();

        mStream = std::make_unique<CudaStream>();
        mManager = std::make_unique<BufferManager>(mStream);
    }

    void TearDown() override {}

    int mDeviceCount;
    std::unique_ptr<BufferManager> mManager;
    BufferManager::CudaStreamPtr mStream;
};

TEST_F(UtilsTest, LoadNpy)
{
    auto const testResourcePath = fs::path{TOP_LEVEL_DIR} / "cpp/tests/resources";
    auto const inputFile = testResourcePath / "data/input_tokens.npy";

    auto loadedTensor = utils::loadNpy(*mManager, inputFile.string(), MemoryType::kCPU);

    ASSERT_EQ(loadedTensor->getSize(), 96);
    EXPECT_EQ(loadedTensor->getShape().nbDims, 2);
    EXPECT_EQ(loadedTensor->getShape().d[0], 8);
    EXPECT_EQ(loadedTensor->getShape().d[1], 12);
}

TEST_F(UtilsTest, LoadNpyRejectsExcessiveRank)
{
    auto const filename = fs::temp_directory_path() / "trtllm-excessive-rank.npy";
    std::string const header = "{'descr': '<f4', 'fortran_order': False, 'shape': (1,1,1,1,1,1,1,1,1), }";
    {
        std::ofstream file(filename, std::ios::binary);
        file.write("\x93NUMPY", 6);
        file.put(1);
        file.put(0);
        auto const headerLength = static_cast<uint16_t>(header.size());
        file.write(reinterpret_cast<char const*>(&headerLength), sizeof(headerLength));
        file.write(header.data(), header.size());
        file.close();
        ASSERT_TRUE(file.good());
    }
    EXPECT_THAT([&]() { (void) utils::loadNpy(*mManager, filename.string(), MemoryType::kCPU); },
        testing::Throws<std::runtime_error>(
            testing::Property(&std::runtime_error::what, testing::HasSubstr("Too many dimensions in npy file"))));
    fs::remove(filename);
}

TEST_F(UtilsTest, LoadStoreNpy)
{
    auto const dims = ITensor::makeShape({2, 1, 2, 1, 2, 1, 2, 1});
    auto constexpr dataType = tensorrt_llm::DataType::kFLOAT;
    ITensor::SharedPtr tensor{BufferManager::cpu(dims, dataType)};
    auto tensorRange = tensor->getBufferRange<float>();
    std::iota(tensorRange.begin(), tensorRange.end(), 0);

    std::string filename{"tensor.npy"};
    utils::saveNpy(*mManager, *tensor, filename);
    auto loadedTensor = utils::loadNpy(*mManager, filename, MemoryType::kCPU);

    ASSERT_EQ(loadedTensor->getSize(), tensor->getSize());
    auto const loadedShape = loadedTensor->getShape();
    ASSERT_EQ(loadedShape.nbDims, tensorrt_llm::Dims::MAX_DIMS);
    for (int i = 0; i < loadedShape.nbDims; ++i)
    {
        EXPECT_EQ(loadedShape.d[i], dims.d[i]);
    }

    auto loadedTensorRange = loadedTensor->getBufferRange<float>();
    for (size_t i = 0; i < tensor->getSize(); ++i)
    {
        EXPECT_EQ(loadedTensorRange[i], tensorRange[i]);
    }
}

TEST_F(UtilsTest, LoadStoreNpyGPU)
{
    auto dims = ITensor::makeShape({2, 3, 4});
    auto constexpr dataType = tensorrt_llm::DataType::kFLOAT;
    ITensor::SharedPtr tensor{BufferManager::cpu(dims, dataType)};
    auto tensorRange = tensor->getBufferRange<float>();
    std::iota(tensorRange.begin(), tensorRange.end(), 0);

    auto deviceTensor = mManager->copyFrom(*tensor, MemoryType::kGPU);

    std::string filename{"tensor.npy"};
    utils::saveNpy(*mManager, *deviceTensor, filename);
    auto loadedTensor = utils::loadNpy(*mManager, filename, MemoryType::kGPU);

    ASSERT_EQ(loadedTensor->getSize(), tensor->getSize());
    EXPECT_EQ(loadedTensor->getShape().nbDims, tensor->getShape().nbDims);
    EXPECT_EQ(loadedTensor->getShape().d[0], tensor->getShape().d[0]);
    EXPECT_EQ(loadedTensor->getShape().d[1], tensor->getShape().d[1]);
    EXPECT_EQ(loadedTensor->getShape().d[2], tensor->getShape().d[2]);

    auto hostTensor = mManager->copyFrom(*loadedTensor, MemoryType::kCPU);

    auto loadedTensorRange = hostTensor->getBufferRange<float>();
    for (size_t i = 0; i < tensor->getSize(); ++i)
    {
        EXPECT_EQ(loadedTensorRange[i], tensorRange[i]);
    }
}
