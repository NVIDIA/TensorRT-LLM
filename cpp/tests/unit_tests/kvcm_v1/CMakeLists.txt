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

add_tllm_gtest(
  blockKeyTest
  OWNER
  batch-manager
  SOURCES
  blockKeyTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  radixBlockTreeTest
  OWNER
  batch-manager
  SOURCES
  radixBlockTreeTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  cacheTransBufferTest
  OWNER
  batch-manager
  SOURCES
  cacheTransBufferTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  bufferIndexHolderTest
  OWNER
  batch-manager
  SOURCES
  bufferIndexHolderTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  capacitySchedulerTest
  OWNER
  batch-manager
  SOURCES
  capacitySchedulerTest.cpp
  LINK_LIBRARIES
  tllm::batch_scheduler
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  combinedSchedulerTest
  OWNER
  batch-manager
  SOURCES
  combinedSchedulerTest.cpp
  LINK_LIBRARIES
  tllm::batch_scheduler
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  evictionPolicyTest
  OWNER
  batch-manager
  SOURCES
  evictionPolicyTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  kvCacheManagerTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;gpu")

# GDS partial-copy cases load the NIXL wrapper at runtime.
if(TARGET tensorrt_llm_nixl_wrapper)
  add_dependencies(kvCacheManagerTest tensorrt_llm_nixl_wrapper)
  set_property(
    TARGET kvCacheManagerTest
    APPEND
    PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:tensorrt_llm_nixl_wrapper>")
endif()

add_tllm_gtest(
  kvCacheManagerFabricFallbackTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerFabricFallbackTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheUtilsTest
  OWNER
  batch-manager
  SOURCES
  kvCacheUtilsTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  truncateBlocksTest
  OWNER
  batch-manager
  SOURCES
  truncateBlocksTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;gpu")
