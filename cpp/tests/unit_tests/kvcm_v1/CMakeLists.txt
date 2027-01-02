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

add_batch_manager_subset(capacitySchedulerTest "-${capacity_pre_merge}" gpu)
add_batch_manager_subset(evictionPolicyTest "${eviction_post_merge}" host)
add_batch_manager_subset(microBatchSchedulerTest "${micro_batch_post_merge}"
                         gpu)

function(add_kvcm_v1_test target hardware)
  add_tllm_gtest(
    ${target}
    OWNER
    batch-manager
    SOURCES
    ../batch_manager/${target}.cpp
    LINK_LIBRARIES
    tllm::kv_cache_legacy
    LABELS
    "unit;batch-manager;${hardware}"
    ${ARGN})
endfunction()

add_kvcm_v1_test(blockKeyTest host)
add_kvcm_v1_test(radixBlockTreeTest host)
add_kvcm_v1_test(cacheTransBufferTest gpu)
add_tllm_gtest(
  cacheFormatterValidationTest
  OWNER
  batch-manager
  SOURCES
  ../batch_manager/cacheFormatterValidationTest.cpp
  LINK_LIBRARIES
  tllm::batch_cache_transceiver
  LABELS
  "unit;batch-manager;gpu")
add_kvcm_v1_test(bufferIndexHolderTest gpu)
add_kvcm_v1_test(kvCacheManagerTest gpu)
add_kvcm_v1_test(kvCacheManagerFabricMemoryTest gpu TEST_FILTER
                 "-${fabric_required}")
add_kvcm_v1_test(kvCacheUtilsTest gpu)
add_kvcm_v1_test(truncateBlocksTest gpu)

# GDS partial-copy cases load the NIXL wrapper at runtime.
if(TARGET tensorrt_llm_nixl_wrapper)
  add_dependencies(kvCacheManagerTest tensorrt_llm_nixl_wrapper)
  set_property(
    TARGET kvCacheManagerTest
    APPEND
    PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:tensorrt_llm_nixl_wrapper>")
endif()
