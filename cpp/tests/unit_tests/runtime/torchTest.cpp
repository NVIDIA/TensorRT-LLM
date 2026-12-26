/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "../common/stubProcessGroup.h"
#include "tensorrt_llm/common/tllmDataType.h"
#include "tensorrt_llm/runtime/bufferManager.h"
#include "tensorrt_llm/runtime/torch.h"
#include "tensorrt_llm/runtime/torchView.h"

#include <cstdint>
#include <memory>
#include <vector>

using namespace tensorrt_llm::runtime;
namespace tc = tensorrt_llm::common;

class TorchTest : public ::testing::Test // NOLINT(cppcoreguidelines-pro-type-member-init)
{
protected:
    void SetUp() override
    {
        mDeviceCount = tc::getDeviceCount();
        if (mDeviceCount > 0)
        {
            mStream = std::make_unique<CudaStream>();
            Torch::setCurrentStream(*mStream);
        }
        else
        {
            GTEST_SKIP();
        }
    }

    void TearDown() override {}

    int mDeviceCount;
    BufferManager::CudaStreamPtr mStream;
};

namespace
{
template <tensorrt_llm::DataType DType>
void checkFilled(IBuffer& buffer, int fillValue)
{
    if (DType == buffer.getDataType())
    {
        EXPECT_THAT(buffer.getBufferRange<typename DataTypeTraits<DType>::type>(), ::testing::Each(fillValue));
    }
}
} // namespace

TEST_F(TorchTest, Aten)
{
    BufferManager manager(mStream);
    auto const shapeTllm = ITensor::makeShape({1, 2, 3, 4});
    auto const shapeAten = TorchUtils::shape(shapeTllm);

    auto const shapeSmall = ITensor::makeShape({1, 2, 3, 2});
    ASSERT_GT(ITensor::volume(shapeTllm), ITensor::volume(shapeSmall));
    auto const shapeLarge = ITensor::makeShape({1, 2, 3, 8});
    ASSERT_LT(ITensor::volume(shapeTllm), ITensor::volume(shapeLarge));

    for (int i = 0; i < shapeAten.size(); ++i)
    {
        EXPECT_EQ(shapeAten[i], shapeTllm.d[i]) << i;
    }

    auto constexpr fillValue = 1;
    auto tensorHostBase = manager.allocate(MemoryType::kPINNED, shapeTllm, tensorrt_llm::DataType::kINT64);

    for (auto memoryType : {MemoryType::kCPU, MemoryType::kGPU, MemoryType::kPINNED})
    {
        for (auto dtype : {tensorrt_llm::DataType::kFLOAT, tensorrt_llm::DataType::kHALF, tensorrt_llm::DataType::kINT8,
                 tensorrt_llm::DataType::kUINT8, tensorrt_llm::DataType::kINT32, tensorrt_llm::DataType::kINT64,
                 tensorrt_llm::DataType::kBF16, tensorrt_llm::DataType::kFP8, tensorrt_llm::DataType::kBOOL})
        {
            ITensor::SharedPtr tensorTllm{manager.allocate(memoryType, shapeTllm, dtype)};

            // Conversion to ATen tensor
            auto tensorAten = Torch::tensor(tensorTllm);
            EXPECT_TRUE(
                (memoryType == MemoryType::kGPU && tensorAten.device().is_cuda()) || tensorAten.device().is_cpu());
            EXPECT_EQ(memoryType == MemoryType::kPINNED, tensorAten.is_pinned());
            EXPECT_EQ(TorchUtils::dataType(dtype), tensorAten.dtype());
            EXPECT_THAT(tensorAten.sizes(), ::testing::ElementsAreArray(shapeAten));
            EXPECT_EQ(tensorAten.data_ptr(), tensorTllm->data());

            if (dtype != tensorrt_llm::DataType::kFP8)
            {
                tensorAten.fill_(c10::Scalar(fillValue));
                auto tensorHost = ITensor::wrap(tensorHostBase->data(), dtype, shapeTllm);
                manager.copy(*tensorTllm, *tensorHost);
                mStream->synchronize();
                checkFilled<tensorrt_llm::DataType::kFLOAT>(*tensorHost, fillValue);
                checkFilled<tensorrt_llm::DataType::kHALF>(*tensorHost, fillValue);
                checkFilled<tensorrt_llm::DataType::kINT8>(*tensorHost, fillValue);
                checkFilled<tensorrt_llm::DataType::kUINT8>(*tensorHost, fillValue);
                checkFilled<tensorrt_llm::DataType::kINT32>(*tensorHost, fillValue);
                checkFilled<tensorrt_llm::DataType::kINT64>(*tensorHost, fillValue);
                checkFilled<tensorrt_llm::DataType::kBF16>(*tensorHost, fillValue);
                checkFilled<tensorrt_llm::DataType::kBOOL>(*tensorHost, fillValue);
            }

            // Conversion back to TRT-LLM tensor
            auto tensorView = TorchView::of(tensorAten);
            EXPECT_EQ(tensorView->getDataType(), dtype);
            EXPECT_EQ(tensorView->getMemoryType(), memoryType);
            EXPECT_EQ(tensorView->getSize(), tensorTllm->getSize());
            EXPECT_EQ(tensorView->getCapacity(), tensorTllm->getCapacity());
            EXPECT_EQ(TorchUtils::shape(tensorView->getShape()), shapeAten);
            EXPECT_EQ(tensorView->data(), tensorTllm->data());

            tensorView->reshape(shapeSmall);
            EXPECT_EQ(TorchUtils::shape(tensorView->getShape()), TorchUtils::shape(shapeSmall));
            EXPECT_LT(tensorView->getSize(), tensorTllm->getSize());
            EXPECT_EQ(tensorView->getSize(), tensorAten.numel());
            EXPECT_EQ(tensorView->data(), tensorTllm->data());
            EXPECT_THROW(tensorView->reshape(shapeLarge), tc::TllmException);

            tensorView->release();
            EXPECT_EQ(tensorView->data(), nullptr);
            EXPECT_EQ(tensorView->getSize(), 0);
        }
    }
}

TEST_F(TorchTest, Resize)
{
    auto devices = {at::Device{at::kCUDA, 0}, at::Device{at::kCPU}};
    for (auto device : devices)
    {
        auto tensorAten = at::randn({1, 2, 3, 4}).to(device);
        auto tensorView = TorchView::of(tensorAten);
        auto size = tensorView->getSize();
        EXPECT_NO_THROW(tensorView->resize(size / 2));
        EXPECT_EQ(tensorView->getSize(), size / 2);
        EXPECT_NO_THROW(tensorView->resize(size * 2));
        EXPECT_EQ(tensorView->getSize(), size * 2);
    }
}

TEST(PgHelperAllgathervTest, ValidatesSizesAndPreservesCollectiveOnOutputMismatch)
{
    using tensorrt_llm::pg_utils::PgHelper;
    using tensorrt_llm::testing::StubProcessGroup;

    // Valid 2-rank control.
    {
        auto pg = c10::make_intrusive<StubProcessGroup>(0, 2,
            [](at::Tensor& out, at::Tensor& in)
            {
                int64_t const maxSize = in.numel();
                out.narrow(0, 0, maxSize).copy_(in);
                auto peer = torch::tensor({30, 40, 50}, out.options());
                out.narrow(0, maxSize, 3).copy_(peer);
            });
        PgHelper helper{pg};
        std::vector<int64_t> input{10, 20};
        std::vector<int64_t> output(5, 0);
        std::vector<int> sizes{2, 3};
        EXPECT_TRUE(helper.allgatherv(std::ref(input), std::ref(output), sizes));
        EXPECT_EQ(pg->allgatherCount(), 1);
        EXPECT_EQ(output, (std::vector<int64_t>{10, 20, 30, 40, 50}));
    }

    // Mismatched sizes vector length rejected before collective.
    {
        auto pg = c10::make_intrusive<StubProcessGroup>(0, 2);
        PgHelper helper{pg};
        std::vector<int64_t> input{1, 2};
        std::vector<int64_t> output(2, 0);
        std::vector<int> sizes{2};
        EXPECT_THROW(helper.allgatherv(std::ref(input), std::ref(output), sizes), tc::TllmException);
        EXPECT_EQ(pg->allgatherCount(), 0);
    }

    // Negative peer count rejected before collective.
    {
        auto pg = c10::make_intrusive<StubProcessGroup>(0, 2);
        PgHelper helper{pg};
        std::vector<int64_t> input{1, 2};
        std::vector<int64_t> output(1, 0);
        std::vector<int> sizes{2, -1};
        EXPECT_THROW(helper.allgatherv(std::ref(input), std::ref(output), sizes), tc::TllmException);
        EXPECT_EQ(pg->allgatherCount(), 0);
    }

    // Rank-local output size mismatch runs the collective first so peers complete, then throws.
    {
        auto pg = c10::make_intrusive<StubProcessGroup>(
            0, 2, [](at::Tensor& out, at::Tensor& in) { out.narrow(0, 0, in.numel()).copy_(in); });
        PgHelper helper{pg};
        std::vector<int64_t> input{1, 2};
        std::vector<int64_t> wrongOutput(3, 0);
        std::vector<int> sizes{2, 2};
        EXPECT_THROW(helper.allgatherv(std::ref(input), std::ref(wrongOutput), sizes), tc::TllmException);
        EXPECT_EQ(pg->allgatherCount(), 1);
    }
}
