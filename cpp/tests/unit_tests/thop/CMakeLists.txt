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
  ncclProfilerUtilsTest
  SOURCES
  ncclProfilerUtilsTest.cpp
  LINK_LIBRARIES
  tllm::common_headers
  CUDA::cudart
  CUDA::cuda_driver
  OWNER
  common
  LABELS
  "unit;common;thop;gpu")

if(${BUILD_PYT})
  add_tllm_gtest(
    fmhaParamsTest
    SOURCES
    fmhaParamsTest.cpp
    LINK_LIBRARIES
    tllm::common_logging
    trtllm_gen_fmha_interface
    ${Python3_LIBRARIES}
    ${TORCH_LIBRARIES}
    OWNER
    runtime
    LABELS
    "unit;runtime;host")
  get_directory_property(
    fmha_params_generated_include_dir
    DIRECTORY "${PROJECT_SOURCE_DIR}/tensorrt_llm" DEFINITION
              TRTLLM_FMHA_PARAMS_GENERATED_INCLUDE_DIR)
  target_include_directories(fmhaParamsTest
                             PRIVATE ${fmha_params_generated_include_dir})

  add_tllm_gtest(
    allreduceTacticCacheTest
    OWNER
    common
    SOURCES
    allreduceTacticCacheTest.cpp
    LINK_LIBRARIES
    tllm::common_logging
    ${TORCH_LIBRARIES}
    CUDA::cudart
    LABELS
    "unit;common;host")
  add_tllm_gtest(
    thUtilsTest
    OWNER
    runtime
    SOURCES
    thUtilsTest.cpp
    eagerMoeWorkspaceTest.cpp
    LINK_LIBRARIES
    tllm::torch_utils
    LABELS
    "unit;runtime;thop;gpu")
  foreach(
    family
    Sequence
    VisualGen
    Decoding
    GemmQuant
    Attention
    Moe
    Distributed)
    if(family STREQUAL "Sequence")
      set(family_target tllm::torch_sequence)
    elseif(family STREQUAL "VisualGen")
      set(family_target tllm::torch_visual_gen)
    elseif(family STREQUAL "Decoding")
      set(family_target tllm::torch_decoding)
    elseif(family STREQUAL "GemmQuant")
      set(family_target tllm::torch_gemm_quant)
    elseif(family STREQUAL "Attention")
      set(family_target tllm::torch_attention)
    elseif(family STREQUAL "Moe")
      set(family_target tllm::torch_moe)
    elseif(family STREQUAL "Distributed")
      set(family_target tllm::torch_distributed)
    else()
      message(FATAL_ERROR "Unknown Torch registration family: ${family}")
    endif()
    add_tllm_gtest(
      torch${family}RegistrationTest
      OWNER
      thop
      SOURCES
      torch${family}RegistrationTest.cpp
      LINK_LIBRARIES
      ${family_target}
      ${TORCH_LIBRARIES}
      LABELS
      "unit;runtime;thop;host")
    if(family STREQUAL "Attention" AND TARGET dspark_attention_h8_src)
      target_compile_definitions(torch${family}RegistrationTest
                                 PRIVATE TLLM_TEST_HAS_DSPARK_ATTENTION_H8)
    endif()
    if(family STREQUAL "Moe" AND "103" IN_LIST CMAKE_CUDA_ARCHITECTURES_ORIG)
      target_compile_definitions(torch${family}RegistrationTest
                                 PRIVATE TLLM_TEST_HAS_SM103_DRAFT_MOE)
    endif()
    if(family STREQUAL "Decoding" AND TARGET dspark_markov_sm103_src)
      target_compile_definitions(torch${family}RegistrationTest
                                 PRIVATE TLLM_TEST_HAS_DSPARK_MARKOV)
    endif()
  endforeach()
endif()
