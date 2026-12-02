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

# minimax_m3 native code; see the modeling_v2 README.
#
# m3/: the family's copies of the MiniMax-M3 multicast all-reduce + RMSNorm,
# low-M MXFP8 GEMM, MSA KV-length update and SM107 TP2 / TP8 sparse decode
# kernels, with their fixes, and the MiniMax-M3 decode kernels several targets
# share (moved from cpp/tensorrt_llm/kernels/minimaxM3*/ and thop/minimaxM3/:
# m3/*.cu below, m3/tp8/ the TP8 long-context sparse decode, m3/sm107/ the
# SM107 kernels of every width, m3/sm107tp{2,4,8}/ those of one width). m31/:
# kernels the MiniMax-M3.1-Flash targets share. msa_vllm_topk/: the MSA top-k
# selection headers. Each target keeps its own code in <target>/csrc/.
add_modeling_v2_family(minimax_m3)

# 100f runs on SM100 / SM103 / SM107; 107a adds exact SM107 code when the build
# includes SM107.
add_modeling_v2_shared(
  minimax_m3
  ARCHS 100f 107a
  SOURCES m3/*.cu m3/*.cpp m3/*/*.cu m3/*/*.cpp m31/*.cu m31/*.cpp
  DEPS cublaslt
  REQUIRES MULTI_DEVICE)

# The kernels moved from cpp/tensorrt_llm/kernels/minimaxM3*/ keep the
# architectures they were built for there: the build's sm_10x family image only
# (100f; several of them guard their bodies on __CUDA_ARCH__ 1000 / 1030, so a
# 107a image would be empty), and the sm_103 TP4 decode attention its
# arch-specific 100a / 103a images (block-scaled tcgen05 MMAs; a placeholder
# image in a build with neither, as before).
file(
  GLOB
  m3_moved_kernels
  CONFIGURE_DEPENDS
  m3/draftStep.cu
  m3/producerPw.cu
  m3/routerGemv.cu
  m3/sampledAccept.cu
  m3/selectLong.cu
  m3/shardAccept.cu
  m3/sparseDecodeLc.cu
  m3/specTail.cu
  m3/targetHead.cu
  m3/*/*.cu
  ../minimax_m3_nvfp4__sm_103__tp8/csrc/*.cu
  ../minimax_m3_nvfp4__sm_107__tp2/csrc/*.cu
  ../minimax_m3_nvfp4__sm_107__tp8/csrc/*.cu)
set_source_files_properties(${m3_moved_kernels} PROPERTIES MODELING_V2_ARCHS
                                                           100f)
file(GLOB m3_sm103_tp4_attention CONFIGURE_DEPENDS
     ../minimax_m3_nvfp4__sm_103__tp4/csrc/*.cu)
set_source_files_properties(${m3_sm103_tp4_attention}
                            PROPERTIES MODELING_V2_ARCHS "100a;103a")

# The sampling kernels match FlashInfer's compilation of the same math; the
# Markov-block sampler is bit for bit the Triton kernels it replaces only
# without FMA contraction.
set_source_files_properties(
  m31/chainSpecSamplingMcFiSm107.cu
  m31/toppRenormDetSm103.cu
  m31/toppRenormDetV3Sm103.cu
  m31/softmaxMcSm103.cu
  m31/softmaxPathBSm107.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/../minimax_m3_1_flash_nvfp4__sm_107__dep/csrc/samplingFromProbsMcFiSm107.cu
  PROPERTIES COMPILE_OPTIONS "--use_fast_math")
set_source_files_properties(m31/markovSamplingSm107.cu
                            PROPERTIES COMPILE_OPTIONS "-fmad=false")

add_modeling_v2_target(
  minimax_m3 minimax_m3_1_flash_nvfp4__sm_107__tp2
  ARCHS 100f 107a
  SOURCES *.cu *.cpp
  REQUIRES MULTI_DEVICE)
add_modeling_v2_target(
  minimax_m3 minimax_m3_1_flash_nvfp4__sm_107__tp4
  ARCHS 100f 107a
  SOURCES *.cu *.cpp
  REQUIRES MULTI_DEVICE)
add_modeling_v2_target(
  minimax_m3 minimax_m3_1_flash_nvfp4__sm_107__tp8
  ARCHS 100f 107a
  REQUIRES MULTI_DEVICE)
add_modeling_v2_target(
  minimax_m3 minimax_m3_1_flash_nvfp4__sm_107__dep
  ARCHS 100f 107a
  SOURCES *.cu *.cpp
  REQUIRES MULTI_DEVICE)
add_modeling_v2_target(
  minimax_m3 minimax_m3_1_flash_nvfp4__sm_107__dep2ctx
  ARCHS 100f 107a
  SOURCES *.cu *.cpp
  REQUIRES MULTI_DEVICE)
# Runs the family's shared code only.
add_modeling_v2_target(minimax_m3 minimax_m3_1_flash_nvfp4__sm_107__tp2ctx
                       ARCHS 100f 107a)

# The MiniMax-M3 targets call the shared code in m3/ (family_ops()), so a build
# that selects only them still builds the family library. Four of them keep the
# kernels only they call in <target>/csrc/ (target_ops()): the sm_103 TP4 decode
# attention, the sm_103 TP8 fused score + select, the sm_107 TP2 draft step and
# sampled accept, and the sm_107 TP8 long-context sparse decode it was validated
# with.
add_modeling_v2_target(
  minimax_m3 minimax_m3_nvfp4__sm_103__tp4
  ARCHS 100f
  SOURCES *.cu *.cpp
  REQUIRES MULTI_DEVICE)
add_modeling_v2_target(
  minimax_m3 minimax_m3_nvfp4__sm_103__tp8
  ARCHS 100f
  SOURCES *.cu *.cpp
  REQUIRES MULTI_DEVICE)
add_modeling_v2_target(
  minimax_m3 minimax_m3_nvfp4__sm_107__tp2
  ARCHS 100f 107a
  SOURCES *.cu *.cpp
  REQUIRES MULTI_DEVICE)
add_modeling_v2_target(
  minimax_m3 minimax_m3_nvfp4__sm_107__tp4
  ARCHS 100f 107a
  REQUIRES MULTI_DEVICE)
add_modeling_v2_target(
  minimax_m3 minimax_m3_nvfp4__sm_107__tp8
  ARCHS 100f 107a
  SOURCES *.cu *.cpp
  REQUIRES MULTI_DEVICE)

# msa_aot/: the optional ahead-of-time build of the MSA kernels the MiniMax-M3.1
# targets call (BUILD_MSA_AOT, off by default: they compile at run time).
if(BUILD_MSA_AOT)
  add_subdirectory(msa_aot)
endif()
