# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION &
# AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0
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

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/batch_manager)
  # Use complementary GoogleTest filters for binaries that span CI groups.
  set(capacity_pre_merge
      "CapacitySchedulerTest.DisaggTransferAdmission*:CapacitySchedulerTest.RequestsSortedByPriorities"
  )
  set(eviction_post_merge "LRUPolicyTest.*")
  set(micro_batch_post_merge "CombinedSchedulerTest.*")
  set(fabric_required
      "KVCacheManagerFabricMemoryTest.AllocatePoolsWithFabricMemory:KVCacheManagerFabricMemoryTest.OffloadOnboardRoundTripWithFabricPrimary"
  )

  function(add_batch_manager_subset target filter hardware)
    set_property(
      DIRECTORY
      APPEND
      PROPERTY TLLM_SHARED_TEST_TARGETS ${target})
    # Keep all labels in one CTest property, as PARSE_ARGV does in
    # add_tllm_gtest.
    tllm_discover_gtest(${target} "unit\;batch-manager\;${hardware}" ""
                        TEST_FILTER "${filter}")
  endfunction()

  add_subdirectory(batch_manager)
  add_subdirectory(kvcm_v1)
  add_subdirectory(kvcm_v1_fabric)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/executor)
  add_subdirectory(executor)
endif()

add_subdirectory(common)
add_subdirectory(kernels)
add_subdirectory(kernels/moe)
add_subdirectory(multi_gpu)
add_subdirectory(runtime)
add_subdirectory(thop)
