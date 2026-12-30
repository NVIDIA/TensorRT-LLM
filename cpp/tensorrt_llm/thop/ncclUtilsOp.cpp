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

#include "tensorrt_llm/common/ncclUtils.h"
#include <torch/custom_class.h>
#include <torch/library.h>

namespace tensorrt_llm::torch_ext
{
//! Graph-owned shared references survive cache retirement and asynchronous replays.
class NcclGraphLease : public torch::CustomClassHolder
{
public:
    explicit NcclGraphLease(int64_t owner)
#if ENABLE_MULTI_DEVICE
        : mCommunicators(common::nccl_util::leaseNcclGraphCommunicators(owner))
#endif
    {
    }

private:
#if ENABLE_MULTI_DEVICE
    std::vector<std::shared_ptr<ncclComm_t>> mCommunicators;
#endif
};
} // namespace tensorrt_llm::torch_ext

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.class_<tensorrt_llm::torch_ext::NcclGraphLease>("NcclGraphLease");
#if ENABLE_MULTI_DEVICE
    using namespace tensorrt_llm::common::nccl_util;
    m.def("create_nccl_graph_comm_owner", &createNcclGraphCommOwner);
    m.def("push_nccl_graph_warmup", &pushNcclGraphWarmup);
    m.def("push_nccl_graph_capture", &pushNcclGraphCapture);
    m.def("pop_nccl_graph_comm_owner", &popNcclGraphCommOwner);
    m.def("push_nccl_graph_profiling", &pushNcclGraphProfiling);
    m.def("pop_nccl_graph_profiling", &popNcclGraphProfiling);
    m.def("release_nccl_graph_comm_owner", &releaseNcclGraphCommOwner);
#else
    m.def("create_nccl_graph_comm_owner", []() -> int64_t { return 0; });
    m.def("push_nccl_graph_warmup", [](int64_t) {});
    m.def("push_nccl_graph_capture", [](int64_t) {});
    m.def("pop_nccl_graph_comm_owner", []() {});
    m.def("push_nccl_graph_profiling", []() {});
    m.def("pop_nccl_graph_profiling", []() {});
    m.def("release_nccl_graph_comm_owner", [](int64_t) { return true; });
#endif
    m.def("lease_nccl_graph_communicators",
        [](int64_t owner) { return c10::make_intrusive<tensorrt_llm::torch_ext::NcclGraphLease>(owner); });
}
