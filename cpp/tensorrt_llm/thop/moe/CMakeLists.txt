# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

# torch.ops.trtllm MoE ops, grouped like kernels/moe/ (marlin/ is thop-only).
# The parent defines th_common_moe; moeOp.cpp holds the primary
# TORCH_LIBRARY(trtllm) block.
file(GLOB_RECURSE SRC_CPP CONFIGURE_DEPENDS *.cpp)
if(NOT "103" IN_LIST CMAKE_CUDA_ARCHITECTURES_ORIG OR FAST_MATH)
  list(REMOVE_ITEM SRC_CPP
       "${CMAKE_CURRENT_SOURCE_DIR}/sm103LowM/sm103DraftMoeOp.cpp")
endif()
target_sources(th_common_moe PRIVATE ${SRC_CPP})

tllm_extend_th_common_family(
  th_common_moe
  LINK_LIBRARIES
  tllm::kernel_moe_prepare
  tllm::kernel_moe_communication
  tllm::kernel_moe_load_balance
  tllm::runtime_moe_load_balance
  tllm::runtime_host_accessible_memory)
