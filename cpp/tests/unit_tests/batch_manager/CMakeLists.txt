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

# Whole-archive keeps the poison listener's static registration in each test.
add_library(tllm_kv_cache_test_support STATIC EXCLUDE_FROM_ALL
            kvCacheManagerV2PoisonCheck.cpp)
target_link_libraries(tllm_kv_cache_test_support
                      PRIVATE tllm::kv_cache_host_memory gtest)
target_compile_features(tllm_kv_cache_test_support PRIVATE cxx_std_20)

add_tllm_gtest(
  radixTreeTest
  OWNER
  batch-manager
  SOURCES
  radixTreeTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  capacitySchedulerTest
  OWNER
  batch-manager
  SOURCES
  capacitySchedulerTest.cpp
  TEST_FILTER
  "${capacity_pre_merge}"
  LINK_LIBRARIES
  tllm::batch_scheduler
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  contextProgressTest
  OWNER
  batch-manager
  SOURCES
  contextProgressTest.cu
  LINK_LIBRARIES
  tllm::batch_scheduler
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  contextTransferCoordinatorTest
  OWNER
  batch-manager
  SOURCES
  contextTransferCoordinatorTest.cpp
  LINK_LIBRARIES
  tllm::context_transfer_consensus
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  evictionPolicyTest
  OWNER
  batch-manager
  SOURCES
  evictionPolicyTest.cpp
  TEST_FILTER
  "-${eviction_post_merge}"
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  kvCacheManagerV2StreamingEventTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2StreamingEventTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  kvCacheManagerV2CudaContextScopeTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2CudaContextScopeTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2ConfigTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2ConfigTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  kvCacheManagerV2DefaultColdPageCodecTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2DefaultColdPageCodecTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2ColdPageTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2ColdPageTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  coldPageCodecTest
  OWNER
  batch-manager
  SOURCES
  coldPageCodecTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2TypedIndexTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2TypedIndexTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  kvCacheManagerV2HostMemTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2HostMemTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2HostMemBackingTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2HostMemBackingTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2SparseRegistrationTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2SparseRegistrationTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2SparseOffloadTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2SparseOffloadTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2StagingBufferTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2StagingBufferTest.cu
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2RemoteIoPoolTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2RemoteIoPoolTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2StatsTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2StatsTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2SlotAllocatorTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2SlotAllocatorTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  kvCacheManagerV2SmallObjectPoolTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2SmallObjectPoolTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  kvCacheManagerV2LocalityTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2LocalityTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu"
  REQUIRES_GPU)

add_tllm_gtest(
  kvCacheManagerV2ReentrantSharedMutexTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2ReentrantSharedMutexTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  kvCacheManagerV2ConcurrencyTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2ConcurrencyTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  kvCacheManagerV2GeneratorTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2GeneratorTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  kvCacheManagerV2DigestPoolTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2DigestPoolTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  kvCacheManagerV2HostDropTest
  OWNER
  batch-manager
  SOURCES
  kvCacheManagerV2HostDropTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache
  $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm_kv_cache_test_support>
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  llmRequestTest
  OWNER
  batch-manager
  SOURCES
  llmRequestTest.cpp
  LINK_LIBRARIES
  tllm::kv_cache_legacy
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  microBatchSchedulerTest
  OWNER
  batch-manager
  SOURCES
  microBatchSchedulerTest.cpp
  TEST_FILTER
  "-${micro_batch_post_merge}"
  LINK_LIBRARIES
  tllm::batch_scheduler
  LABELS
  "unit;batch-manager;host")

add_tllm_gtest(
  peftCacheManagerTest
  OWNER
  batch-manager
  SOURCES
  peftCacheManagerTest.cpp
  LINK_LIBRARIES
  tllm::peft_cache
  tllm::runtime_numpy
  LABELS
  "unit;batch-manager;gpu")

add_tllm_gtest(
  rnnCacheFormatterTest
  OWNER
  batch-manager
  SOURCES
  rnnCacheFormatterTest.cpp
  LINK_LIBRARIES
  tllm::batch_rnn_cache_routing
  LABELS
  "unit;batch-manager;rnn;host")

add_tllm_gtest(
  agentTreeTest
  OWNER
  batch-manager
  SOURCES
  agentTreeTest.cpp
  LINK_LIBRARIES
  tllm::batch_scheduler
  LABELS
  "unit;batch-manager;host")
