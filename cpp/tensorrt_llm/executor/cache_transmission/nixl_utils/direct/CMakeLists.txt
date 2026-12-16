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

# Direct peer copy for the NIXL transfer agent: maps the VRAM peers export and
# copies to it with an SM kernel or the copy engine. It needs no NIXL, so its
# tests link it alone.
add_library(
  tllm_executor_direct_peer_copy STATIC EXCLUDE_FROM_ALL
  copyExecutor.cpp
  copyKernel.cu
  copyPlan.cpp
  cudaDriverOps.cpp
  directPeerCopyImpl.cpp
  exportBlob.cpp
  fdExchange.cpp
  localMemory.cpp
  peerTable.cpp
  reaper.cpp
  regionMapping.cpp)
add_library(tllm::executor_direct_peer_copy ALIAS
            tllm_executor_direct_peer_copy)
target_link_libraries(
  tllm_executor_direct_peer_copy
  PUBLIC tllm::common_logging CUDA::cuda_driver Threads::Threads
  PRIVATE tllm::common_cuda CUDA::cudart)
target_compile_features(tllm_executor_direct_peer_copy PUBLIC cxx_std_20)
set_target_properties(
  tllm_executor_direct_peer_copy
  PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON)
