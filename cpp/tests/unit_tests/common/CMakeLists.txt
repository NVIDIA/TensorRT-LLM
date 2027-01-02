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
  cudaProfilerUtilsTest
  OWNER
  common
  SOURCES
  cudaProfilerUtilsTest.cpp
  LINK_LIBRARIES
  tllm::common_profiler
  LABELS
  "unit;common;host")
add_tllm_gtest(
  cudaUtilsTest
  OWNER
  common
  SOURCES
  cudaUtilsTest.cpp
  LINK_LIBRARIES
  tllm::runtime_buffers
  LABELS
  "unit;common;gpu")
add_tllm_gtest(
  attentionWorkspaceTest
  OWNER
  common
  SOURCES
  attentionWorkspaceTest.cpp
  LINK_LIBRARIES
  tllm::common_attention_workspace
  LABELS
  "unit;common;attention;host")
add_tllm_gtest(
  memoryUtilsTest
  OWNER
  common
  SOURCES
  memoryUtilsTest.cu
  LINK_LIBRARIES
  tllm::common_cuda
  LABELS
  "unit;common;host")
add_tllm_gtest(
  nativeMemoryTest
  OWNER
  common
  SOURCES
  nativeMemoryTest.cpp
  LINK_LIBRARIES
  tllm::common_native_memory
  CUDA::cudart
  LABELS
  "unit;common;gpu")
add_tllm_gtest(
  optionalRefTest
  OWNER
  common
  SOURCES
  optionalRefTest.cpp
  LINK_LIBRARIES
  tllm::common_headers
  LABELS
  "unit;common;host")
add_tllm_gtest(
  quantizationTest
  OWNER
  common
  SOURCES
  quantizationTest.cpp
  LINK_LIBRARIES
  tllm::common_headers
  LABELS
  "unit;common;host")
add_tllm_gtest(
  stlUtilsTest
  OWNER
  common
  SOURCES
  stlUtilsTest.cpp
  LINK_LIBRARIES
  tllm::common_headers
  LABELS
  "unit;common;host")
add_tllm_gtest(
  stringUtilsTest
  OWNER
  common
  SOURCES
  stringUtilsTest.cpp
  LINK_LIBRARIES
  tllm::common_error
  LABELS
  "unit;common;host")
add_tllm_gtest(
  timestampUtilsTest
  OWNER
  common
  SOURCES
  timestampUtilsTest.cpp
  LINK_LIBRARIES
  tllm::common_logging
  Threads::Threads
  LABELS
  "unit;common;host")
add_tllm_gtest(
  tllmExceptionTest
  OWNER
  common
  SOURCES
  tllmExceptionTest.cpp
  LINK_LIBRARIES
  tllm::common_logging
  LABELS
  "unit;common;host")
add_library(packageLocationProbeLib SHARED EXCLUDE_FROM_ALL
            packageLocationProbeLib.cpp)
target_link_libraries(packageLocationProbeLib PRIVATE tllm::common_error)
target_compile_features(packageLocationProbeLib PRIVATE cxx_std_20)
if(NOT WIN32)
  # Bind probe helper calls to the probe DSO's own packageLocation copy rather
  # than the test binary's.
  target_link_options(packageLocationProbeLib PRIVATE "LINKER:-Bsymbolic")
endif()
add_tllm_gtest(
  packageLocationTest
  OWNER
  common
  SOURCES
  packageLocationTest.cpp
  LINK_LIBRARIES
  tllm::common_error
  ${CMAKE_DL_LIBS}
  LABELS
  "unit;common;host")
add_dependencies(packageLocationTest packageLocationProbeLib)
if(TARGET trtllm_gen_fmha_interface)
  target_link_libraries(packageLocationTest PRIVATE trtllm_gen_fmha_interface)
  target_compile_definitions(packageLocationTest
                             PRIVATE TRTLLM_TEST_HAS_FMHA_INTERFACE=1)
endif()
add_tllm_gtest(
  deepGemmCompilerTest
  OWNER
  common
  SOURCES
  deepGemmCompilerTest.cu
  LINK_LIBRARIES
  tllm::common_logging
  LABELS
  "unit;common;host")
add_tllm_gtest(
  cudaDriverWrapperTest
  OWNER
  common
  SOURCES
  cudaDriverWrapperTest.cpp
  LINK_LIBRARIES
  tllm::common_cuda
  CUDA::cuda_driver
  LABELS
  "unit;common;gpu")
add_tllm_gtest(
  loggerTest
  OWNER
  common
  SOURCES
  loggerTest.cpp
  LINK_LIBRARIES
  tllm::common_logging
  Threads::Threads
  LABELS
  "unit;common;host")

add_tllm_gtest(
  ncclWindowSupportTest
  OWNER
  common
  SOURCES
  ncclWindowSupportTest.cpp
  LINK_LIBRARIES
  tllm::common_nccl
  LABELS
  "unit;common;nccl;host")

if(BUILD_PYT)
  add_tllm_gtest(
    profilerTest
    OWNER
    common
    SOURCES
    profilerTest.cpp
    LINK_LIBRARIES
    tllm::common_profiler_metadata
    LABELS
    "unit;common;host")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND ENABLE_NANOBIND_PROFILING)
    target_compile_definitions(
      profilerTest PRIVATE TRTLLM_ENABLE_NANOBIND_PROFILING=1
                           NB_NAME_PROPERTY_ACCESSORS)
    target_link_libraries(profilerTest PRIVATE nanobind-trtllm-profiled-static
                                               Python3::Python)
  endif()
  target_compile_definitions(
    profilerTest
    PRIVATE
      TRTLLM_PROFILER_SELECTOR_CASES="${TOP_LEVEL_DIR}/tests/unittest/profiler_selector_cases.json"
  )
endif()

if(ENABLE_MULTI_DEVICE AND BUILD_PYT)
  add_tllm_gtest(
    ncclTuningSupportTest
    OWNER
    common
    SOURCES
    ncclTuningSupportTest.cpp
    LINK_LIBRARIES
    tllm::common_nccl
    LABELS
    "unit;common;nccl;host")
endif()

add_tllm_gtest(
  ncclGraphPolicyTest
  OWNER
  common
  SOURCES
  ncclGraphPolicyTest.cpp
  ../../../tensorrt_llm/common/envUtils.cpp
  LINK_LIBRARIES
  tllm::common_cuda
  LABELS
  "unit;common;host")
target_compile_definitions(
  ncclGraphPolicyTest PRIVATE ENABLE_MULTI_DEVICE=$<BOOL:${ENABLE_MULTI_DEVICE}>
                              TRTLLM_NCCL_SYSTEM_CONFIG_FILE="/dev/null")
if(ENABLE_MULTI_DEVICE)
  target_link_libraries(ncclGraphPolicyTest PRIVATE ${NCCL_LIB})
endif()
