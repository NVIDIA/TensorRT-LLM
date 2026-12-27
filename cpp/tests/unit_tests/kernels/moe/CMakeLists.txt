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

add_tllm_gtest(
  moeRebalanceHaloQTest
  OWNER
  kernel
  SOURCES
  moeRebalanceHaloQTest.cu
  LINK_LIBRARIES
  ${CUDA_RT_LIB}
  LABELS
  "unit;kernels;moe-load-balance;gpu")

set(_mv2_models_dir
    "${PROJECT_SOURCE_DIR}/../tensorrt_llm/_torch/modeling_v2/models")

add_library(
  qwen_fp8_moe_front_padding_test_objs OBJECT
  EXCLUDE_FROM_ALL
  "${_mv2_models_dir}/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/csrc/fp8BlockScaleMoeFront.cu"
  qwenFp8MoeFrontPaddingTest.cpp)
target_compile_features(qwen_fp8_moe_front_padding_test_objs PRIVATE cxx_std_20)
target_compile_definitions(
  qwen_fp8_moe_front_padding_test_objs
  PRIVATE TRTLLM_MV2_SCOPE=qwen4_exp::qwen3_8_flash_next_fp8_sm_10x_default)
target_include_directories(qwen_fp8_moe_front_padding_test_objs
                           PRIVATE "${_mv2_models_dir}")
target_link_libraries(
  qwen_fp8_moe_front_padding_test_objs PRIVATE tllm::common_environment
                                               tllm::runtime_buffers gtest)
set_cuda_architectures(qwen_fp8_moe_front_padding_test_objs 90 100f)

add_library(
  glm_fused_router_padding_test_objs OBJECT
  EXCLUDE_FROM_ALL
  "${_mv2_models_dir}/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/csrc/glmMoeFusedRouter.cu"
  glmFusedRouterPaddingTest.cpp)
target_compile_features(glm_fused_router_padding_test_objs PRIVATE cxx_std_20)
target_compile_definitions(
  glm_fused_router_padding_test_objs
  PRIVATE TRTLLM_MV2_SCOPE=glm_moe_dsa::glm_5_2_nvfp4_sm_107_low_latency)
target_include_directories(glm_fused_router_padding_test_objs
                           PRIVATE "${_mv2_models_dir}")
target_link_libraries(
  glm_fused_router_padding_test_objs PRIVATE tllm::common_environment
                                             tllm::runtime_buffers gtest)
set_cuda_architectures(glm_fused_router_padding_test_objs 100f)

add_tllm_gtest(
  modelingV2MoeRoutingPaddingTest
  OWNER
  kernel
  SOURCES
  routeMapPaddingCheck.cpp
  miniMax2RoutingPaddingTest.cpp
  $<TARGET_OBJECTS:qwen_fp8_moe_front_padding_test_objs>
  $<TARGET_OBJECTS:glm_fused_router_padding_test_objs>
  LINK_LIBRARIES
  tllm::common_environment
  tllm::runtime_buffers
  tllm::kernel_trtllm_gen_moe_routing
  ${CUDA_RT_LIB}
  LABELS
  "unit;kernels;moe-routing;gpu")
