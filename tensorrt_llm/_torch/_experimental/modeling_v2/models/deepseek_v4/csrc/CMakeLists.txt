#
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
#

# deepseek_v4 native code. Each target keeps its own in <target>/csrc/; see the
# modeling_v2 README.
add_modeling_v2_family(deepseek_v4)

# The Cake sparse-MLA decode bodies and their fp32 split merge, adapted from
# FlashInfer, are compiled with FlashInfer's JIT flag -use_fast_math, so they
# match FlashInfer's build of the same code bit for bit.
get_filename_component(
  v41_flash_1017_csrc
  "${CMAKE_CURRENT_SOURCE_DIR}/../v41_flash_1017__sm_120__tp4_moetp2ep2/csrc"
  ABSOLUTE)
set_source_files_properties(
  ${v41_flash_1017_csrc}/cake_sparse_mla_dsv41_mixed_h16_single_default.cu
  ${v41_flash_1017_csrc}/cake_sparse_mla_dsv41_mixed_h16_dual_default.cu
  ${v41_flash_1017_csrc}/cake_sparse_mla_dsv41_mixed_dual_sa_lq_el_pw_h16_fold.cu
  ${v41_flash_1017_csrc}/cakeSparseMlaDsv41Mixed.cu
  PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# DeepSeek-V4.1-Flash-1017 on RTX PRO 6000 (SM120), TP4 attention with MoE
# TP2 x EP2. Its kernels guard on __CUDA_ARCH__ == 1200 (sm_120 family).
add_modeling_v2_target(
  deepseek_v4 v41_flash_1017__sm_120__tp4_moetp2ep2
  ARCHS 120f
  SOURCES *.cu *.cpp)
