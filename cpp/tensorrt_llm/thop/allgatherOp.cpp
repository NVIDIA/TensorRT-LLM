/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "tensorrt_llm/common/ncclUtils.h"
#include "tensorrt_llm/common/opUtils.h"
#include "tensorrt_llm/runtime/torchUtils.h"
#include "tensorrt_llm/runtime/utils/mpiUtils.h"
#include "tensorrt_llm/runtime/utils/pgUtils.h"

#include <c10/cuda/CUDAStream.h>
#include <cassert>
#include <set>
#include <string>
#include <torch/extension.h>
#include <vector>
#if ENABLE_MULTI_DEVICE
#include <nccl.h>
#include <torch/csrc/distributed/c10d/FileStore.hpp>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#endif // ENABLE_MULTI_DEVICE

using tensorrt_llm::pg_utils::PgHelper;

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
#if ENABLE_MULTI_DEVICE

namespace
{

class AllgatherOp
{
public:
    AllgatherOp(std::set<int> group)
        : mGroup(std::move(group))
    {
    }

    ~AllgatherOp() = default;

    int initialize()
    {
        TLLM_LOG_TRACE("%s start for rank %d", __PRETTY_FUNCTION__, COMM_SESSION.getRank());
        mNcclComm = getComm(mGroup);
        TLLM_LOG_TRACE("%s stop for rank %d", __PRETTY_FUNCTION__, COMM_SESSION.getRank());
        return 0;
    }

    std::vector<torch::Tensor> run_list(torch::TensorList input_list, torch::optional<torch::List<int64_t>> sizes)
    {
        TLLM_CHECK_WITH_INFO(mNcclComm.get() != nullptr, "mNcclComm should be initialized before used");
        bool use_nccl_allgather = !sizes.has_value()
            || std::all_of(sizes.value().begin(), sizes.value().end(),
                [&sizes](int64_t size) { return size == sizes.value()[0]; });
        int64_t sum_sizes
            = sizes.has_value() ? std::accumulate(sizes.value().begin(), sizes.value().end(), 0, std::plus<>{}) : 0;
        std::vector<torch::Tensor> output_list;
        output_list.reserve(input_list.size());
        if (input_list.empty())
        {
            return {};
        }
        auto const streamForComm = at::cuda::getCurrentCUDAStream(input_list[0].get_device());
        auto const comm = common::nccl_util::getExecutionComm(mNcclComm, mGroup, streamForComm);
        ncclGroupStart();
        for (auto const& input : input_list)
        {
            auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
            auto type = tensorrt_llm::runtime::TorchUtils::dataType(input.scalar_type());
            std::vector<int64_t> outputShape = input.sizes().vec();
            if (sizes.has_value())
            {
                outputShape[0] = sum_sizes;
            }
            else
            {
                outputShape[0] *= mGroup.size();
            }
            auto output = torch::empty(outputShape, input.options());
            if (use_nccl_allgather)
            {
                ncclAllGather(
                    input.data_ptr(), output.mutable_data_ptr(), input.numel(), (*getDtypeMap())[type], *comm, stream);
            }
            else
            {
                size_t numel_base
                    = std::accumulate(outputShape.cbegin() + 1, outputShape.cend(), 1, std::multiplies<>{});
                int64_t split_offset = 0;
                for (int root = 0; root < static_cast<int>(mGroup.size()); ++root)
                {
                    auto split_size = sizes.value()[root];
                    ncclBroadcast(input.data_ptr(),
                        output.index({torch::indexing::Slice(split_offset, torch::indexing::None)}).mutable_data_ptr(),
                        numel_base * split_size, (*getDtypeMap())[type], root, *comm, stream);
                    split_offset += split_size;
                }
            }
            output_list.push_back(output);
        }
        NCCLCHECK_THROW(ncclGroupEnd());
        return output_list;
    }

    torch::Tensor run(torch::Tensor input, torch::optional<torch::List<int64_t>> sizes)
    {
        return run_list({input}, sizes)[0];
    }

private:
    std::set<int> mGroup;
    std::shared_ptr<ncclComm_t> mNcclComm;
};

class AllgatherPgOp
{
public:
    AllgatherPgOp(std::set<int> group, c10::intrusive_ptr<c10d::ProcessGroup> const& process_group_)
        : mGroup(std::move(group))
        , mProcessGroup(process_group_)
    {
    }

    ~AllgatherPgOp() = default;

    int initialize() noexcept
    {
        TLLM_LOG_TRACE("%s start for rank %d", __PRETTY_FUNCTION__, mProcessGroup->getRank());
        return 0;
    }

    std::pair<torch::Tensor, c10::intrusive_ptr<c10d::Work>> run(
        torch::Tensor input, torch::optional<torch::List<int64_t>> sizes, bool coalescing = false)
    {
        TLLM_CHECK_WITH_INFO(mProcessGroup.get() != nullptr, "mProcessGroup should be initialized before used");
        std::vector<int64_t> outputShape = input.sizes().vec();
        if (sizes.has_value())
        {
            outputShape[0] = std::accumulate(sizes.value().begin(), sizes.value().end(), 0, std::plus<>{});
        }
        else
        {
            outputShape[0] *= mGroup.size();
        }
        auto output = torch::empty(outputShape, input.options());

        PgHelper pgh{mProcessGroup};

        c10::intrusive_ptr<c10d::Work> work;
        if (sizes.has_value())
        {
            std::vector inputs{input};
            int64_t split_offset = 0;
            std::vector<torch::Tensor> outputTensors{};
            for (int root = 0; root < static_cast<int>(mGroup.size()); ++root)
            {
                auto split_size = sizes.value()[root];
                outputTensors.push_back(
                    output.index({torch::indexing::Slice(split_offset, split_offset + split_size)}));
                split_offset += split_size;
            }
            std::vector<std::vector<torch::Tensor>> outputs{outputTensors};
            work = mProcessGroup->allgather(outputs, inputs, {});
        }
        else
        {
            work = pgh.allgather(input, output, {});
        }

        if (!coalescing)
        {
            PGCHECK_THROW_WITH_INFO(work, "ProcessGroup: allgather");
            return {output, nullptr};
        }

        return {output, work};
    }

    std::vector<torch::Tensor> run_list(torch::TensorList input_list, torch::optional<torch::List<int64_t>> sizes)
    {
        std::vector<torch::Tensor> output_list;
        std::vector<c10::intrusive_ptr<c10d::Work>> work_list;
        output_list.reserve(input_list.size());
        work_list.reserve(input_list.size());
        mProcessGroup->startCoalescing(c10::DeviceType::CUDA);
        for (auto const& input : input_list)
        {
            auto [output, work] = run(input, sizes, true);
            output_list.push_back(output);
            work_list.push_back(work); // Hold work objects (input & output tensors) until endCoalescing wait finished
        }
        if (auto work = mProcessGroup->endCoalescing(c10::DeviceType::CUDA))
        {
            PGCHECK_THROW_WITH_INFO(work, "ProcessGroup: allgather, end coalescing");
        }
        return output_list;
    }

private:
    std::set<int> mGroup;
    c10::intrusive_ptr<c10d::ProcessGroup> mProcessGroup;
};

} // namespace

#endif // ENABLE_MULTI_DEVICE

void allgatherIntoTensor(
    torch::Tensor input, torch::Tensor output, torch::List<int64_t> ranks, torch::optional<std::string> groupName)
{
    auto const numRanks = static_cast<int64_t>(ranks.size());
    TLLM_CHECK_WITH_INFO(input.is_cuda() && output.is_cuda(), "All-gather buffers must be CUDA tensors");
    TLLM_CHECK_WITH_INFO(input.is_contiguous() && output.is_contiguous(), "All-gather buffers must be contiguous");
    TLLM_CHECK_WITH_INFO(input.device() == output.device() && input.scalar_type() == output.scalar_type(),
        "All-gather buffers must have the same device and dtype");
    TLLM_CHECK_WITH_INFO(
        numRanks > 0 && output.numel() == input.numel() * numRanks, "All-gather output must hold one input per rank");
    if (numRanks == 1)
    {
        output.view_as(input).copy_(input);
        return;
    }
#if ENABLE_MULTI_DEVICE
    if (groupName.has_value())
    {
        auto pg = c10d::resolve_process_group(groupName.value());
        TLLM_CHECK_WITH_INFO(pg->getSize() == numRanks, "All-gather process-group size mismatch");
        PgHelper pgh{pg};
        auto work = pgh.allgather(input, output, {});
        PGCHECK_THROW_WITH_INFO(work, "ProcessGroup: allgather into tensor");
    }
    else
    {
        std::set<int> group(ranks.begin(), ranks.end());
        TLLM_CHECK_WITH_INFO(group.size() == ranks.size(), "All-gather ranks must be unique");
        auto comm = common::nccl_util::getExecutionComm(
            getComm(group), group, at::cuda::getCurrentCUDAStream(input.get_device()));
        auto type = tensorrt_llm::runtime::TorchUtils::dataType(input.scalar_type());
        auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
        NCCLCHECK_THROW(ncclAllGather(
            input.data_ptr(), output.mutable_data_ptr(), input.numel(), (*getDtypeMap())[type], *comm, stream));
    }
#else
    TLLM_THROW("Multi-rank all-gather requires ENABLE_MULTI_DEVICE");
#endif
}

torch::Tensor allgather(torch::Tensor input, torch::optional<torch::List<int64_t>> sizes, torch::List<int64_t> group_)
{
#if ENABLE_MULTI_DEVICE
    std::set<int> group;
    for (int64_t rank : group_)
    {
        group.insert(static_cast<int>(rank));
    }
    AllgatherOp op(group);
    op.initialize();
    auto output = op.run(input, sizes);
    return output;
#else
    return input;
#endif // ENABLE_MULTI_DEVICE
}

torch::Tensor allgather_pg(torch::Tensor input, torch::optional<torch::List<int64_t>> sizes,
    torch::List<int64_t> group_, c10::intrusive_ptr<c10d::ProcessGroup> const& process_group_)
{
#if ENABLE_MULTI_DEVICE
    std::set<int> group;
    for (int64_t rank : group_)
    {
        group.insert(static_cast<int>(rank));
    }
    AllgatherPgOp op(group, process_group_);
    op.initialize();
    auto [output, _] = op.run(input, sizes);
    return output;
#else
    return input;
#endif // ENABLE_MULTI_DEVICE
}

std::vector<torch::Tensor> allgather_list(
    torch::TensorList input_list, torch::optional<torch::List<int64_t>> sizes, torch::List<int64_t> group_)
{
#if ENABLE_MULTI_DEVICE
    std::set<int> group;
    for (int64_t rank : group_)
    {
        group.insert(static_cast<int>(rank));
    }
    AllgatherOp op(group);
    op.initialize();
    auto output_list = op.run_list(input_list, sizes);
    return output_list;
#else
    return input_list.vec();
#endif // ENABLE_MULTI_DEVICE
}

std::vector<torch::Tensor> allgather_list_pg(torch::TensorList input_list, torch::optional<torch::List<int64_t>> sizes,
    torch::List<int64_t> group_, c10::intrusive_ptr<c10d::ProcessGroup> const& process_group_)
{
#if ENABLE_MULTI_DEVICE
    std::set<int> group;
    for (int64_t rank : group_)
    {
        group.insert(static_cast<int>(rank));
    }
    AllgatherPgOp op(group, process_group_);
    op.initialize();
    auto output_list = op.run_list(input_list, sizes);
    return output_list;
#else
    return input_list.vec();
#endif // ENABLE_MULTI_DEVICE
}

torch::Tensor allgather_pg_by_name(torch::Tensor input, torch::optional<torch::List<int64_t>> sizes,
    torch::List<int64_t> group, std::string const& group_name)
{
#if ENABLE_MULTI_DEVICE
    return allgather_pg(std::move(input), std::move(sizes), std::move(group), c10d::resolve_process_group(group_name));
#else
    return input;
#endif
}

std::vector<torch::Tensor> allgather_list_pg_by_name(torch::TensorList input_list,
    torch::optional<torch::List<int64_t>> sizes, torch::List<int64_t> group, std::string const& group_name)
{
#if ENABLE_MULTI_DEVICE
    return allgather_list_pg(input_list, std::move(sizes), std::move(group), c10d::resolve_process_group(group_name));
#else
    return input_list.vec();
#endif
}

} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def("allgather_into_tensor(Tensor input, Tensor(a!) output, int[] group, str? group_name=None) -> ()");
    m.def("allgather(Tensor input, SymInt[]? sizes, int[] group) -> Tensor");
    m.def(
        "allgather_pg(Tensor input, SymInt[]? sizes, int[] group, __torch__.torch.classes.c10d.ProcessGroup "
        "process_group) -> Tensor");
    m.def("allgather_pg_by_name(Tensor input, SymInt[]? sizes, int[] group, str group_name) -> Tensor");
    m.def("allgather_list(Tensor[] input_list, SymInt[]? sizes, int[] group) -> Tensor[]");
    m.def(
        "allgather_list_pg(Tensor[] input_list, SymInt[]? sizes, int[] group, "
        "__torch__.torch.classes.c10d.ProcessGroup process_group) -> Tensor[]");
    m.def("allgather_list_pg_by_name(Tensor[] input_list, SymInt[]? sizes, int[] group, str group_name) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("allgather_into_tensor", &tensorrt_llm::torch_ext::allgatherIntoTensor);
    m.impl("allgather", &tensorrt_llm::torch_ext::allgather);
    m.impl("allgather_pg", &tensorrt_llm::torch_ext::allgather_pg);
    m.impl("allgather_pg_by_name", &tensorrt_llm::torch_ext::allgather_pg_by_name);
    m.impl("allgather_list", &tensorrt_llm::torch_ext::allgather_list);
    m.impl("allgather_list_pg", &tensorrt_llm::torch_ext::allgather_list_pg);
    m.impl("allgather_list_pg_by_name", &tensorrt_llm::torch_ext::allgather_list_pg_by_name);
}
