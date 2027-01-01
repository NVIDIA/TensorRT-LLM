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

# deepseek_v41 native code: the SM107 lineage of the CSA2 sparse decode, shared
# by the dep16 and dep2 ModelCores (107a holds the SM107 instances; 100f lets
# every SM100-family build load the library). Target code lives in
# <target>/csrc/.
add_modeling_v2_family(deepseek_v41)

add_modeling_v2_shared(
  deepseek_v41
  ARCHS 100f 107a
  SOURCES *.cu *.cpp)

# The flags of the engine's kernels/csa2SparseDecode.
set_source_files_properties(
  csa2SparseDecodeSc.cu PROPERTIES COMPILE_OPTIONS
                                   "--use_fast_math;--expt-relaxed-constexpr")

add_modeling_v2_target(deepseek_v41 flash_nvfp4__sm_107__dep2 ARCHS 100f 107a)
add_modeling_v2_target(deepseek_v41 flash_nvfp4__sm_107__dep16 ARCHS 100f 107a)

# DeepSeek-V4.1-Flash (native release) on RTX PRO 6000 (SM120), TP4 attention
# with MoE TP2 x EP2.
add_modeling_v2_target(
  deepseek_v41 flash_mxfp4__sm_120__tp4_moe_tp2_ep2
  ARCHS 120f
  SOURCES *.cu *.cpp)
