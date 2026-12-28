#
# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION &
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
#

add_subdirectory(cutlass_kernels)
add_subdirectory(moe)
add_subdirectory(flashMLA)
add_subdirectory(contextFusedMultiHeadAttention)
add_subdirectory(decoderMaskedMultiheadAttention)
add_subdirectory(selectiveScan)
add_subdirectory(userbuffers)
add_subdirectory(trtllmGenKernels)
add_subdirectory(fusedLayernormKernels)
add_subdirectory(groupRmsNormKernels)
add_subdirectory(llama4MinLatencyKernels)
add_subdirectory(dsv3MinLatencyKernels)
add_subdirectory(causalConv1d)
add_subdirectory(fusedGatedRMSNormQuant)
add_subdirectory(mamba2MTPSSMCache)
add_subdirectory(kdaDecode)
add_subdirectory(kimiK3AttnRes)
add_subdirectory(mhcKernels)
add_subdirectory(compressorKernels)
add_subdirectory(csa2SparseContext)
add_subdirectory(csa2SparseDecode)
add_subdirectory(csa2Indexer)
add_subdirectory(csa2Sm103Kernels)
add_subdirectory(engramKernels)
add_subdirectory(fusedSampling)

add_library(bf16_lm_head_sm103_src OBJECT lmHeadArgmax/bf16LmHeadArgmaxSm103.cu)
set_property(TARGET bf16_lm_head_sm103_src PROPERTY POSITION_INDEPENDENT_CODE
                                                    ON)
set_cuda_architectures(bf16_lm_head_sm103_src 103)

add_library(tllm_kernel_kv_cache_copy STATIC kvCachePartialCopy.cu)
add_library(tllm::kernel_kv_cache_copy ALIAS tllm_kernel_kv_cache_copy)
target_link_libraries(tllm_kernel_kv_cache_copy PUBLIC tllm::common_cuda)
target_compile_features(tllm_kernel_kv_cache_copy PUBLIC cxx_std_20)
set_target_properties(
  tllm_kernel_kv_cache_copy PROPERTIES POSITION_INDEPENDENT_CODE ON
                                       CUDA_RESOLVE_DEVICE_SYMBOLS ON)
add_cuda_architectures(tllm_kernel_kv_cache_copy 89)

# Lower CUDA optimization level when FAST_BUILD is enabled to speed up
# compilation. CMake by default adds -O3 to CMAKE_CUDA_FLAGS_RELEASE. We
# override it here before creating the target to avoid the "incompatible
# redefinition" warning.
if(FAST_BUILD)
  string(REPLACE "-O3" "-O1" CMAKE_CUDA_FLAGS_RELEASE
                 "${CMAKE_CUDA_FLAGS_RELEASE}")
  string(REPLACE "-O3" "-O1" CMAKE_CUDA_FLAGS_RELWITHDEBINFO
                 "${CMAKE_CUDA_FLAGS_RELWITHDEBINFO}")
  message(
    STATUS "FAST_BUILD enabled for kernels: using -O1 for CUDA compilation")
endif()

include(kernelComponents.cmake)
include(residualKernelComponents.cmake)
set(TLLM_KERNEL_COMPONENT_TARGETS
    ${TLLM_KERNEL_COMPONENT_TARGETS}
    PARENT_SCOPE)

# Marlin builds Ada/Hopper and SM12x kernels; unsupported device passes emit
# empty stubs. kernels_src packages the objects for legacy aggregate consumers.
add_library(
  marlin_src OBJECT
  marlin/marlin_nvfp4_dispatch_utils.cpp marlin/marlin_nvfp4_gemm.cu
  marlin/marlin_nvfp4_moe_gemm.cu marlin/marlin_repack.cu)
set_property(TARGET marlin_src PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET marlin_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(
  marlin_src
  PRIVATE
    $<TARGET_PROPERTY:${INTERNAL_CUTLASS_KERNELS_TARGET},INTERFACE_INCLUDE_DIRECTORIES>
)
target_link_libraries(marlin_src PRIVATE trtllm_gen_fmha_interface)
set_cuda_architectures(marlin_src 89 90 120f)

# MiniMax-M3 decode attention: block-scaled tcgen05 MMAs (.scale_vec::1X) exist
# on the arch-specific sm_100a / sm_103a targets only, not on the sm_100f family
# target the rest of this library builds. Other targets compile kernels that
# trap.
add_library(
  minimax_m3_attn_src OBJECT minimaxM3/fusedDecodeAttn.cu minimaxM3/attnMega.cu
                             minimaxM3/attnC1.cu)
set_property(TARGET minimax_m3_attn_src PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET minimax_m3_attn_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
set_cuda_architectures(minimax_m3_attn_src 100 103)

add_library(dspark_stage0_src OBJECT dsparkStage0/dsparkStage0.cu)
set_property(TARGET dspark_stage0_src PROPERTY POSITION_INDEPENDENT_CODE ON)
set_cuda_architectures(dspark_stage0_src 103)
# Preserve subnormal FP32 RoPE operands in the validated table gather.
if(FAST_MATH)
  target_compile_definitions(dspark_stage0_src PRIVATE PLACEHOLDER_KERNELS)
endif()

# MiniMax-M3 sm_107 decode kernels (minimaxM3Sm107Tp{2,4,8}/): written for
# sm_107 only (PDL griddepcontrol, sm_10x-only PTX), so they are compiled for
# the sm_10x entries of this build's architectures only, including the sm_100f
# family, not for the older ones. A build without an sm_10x architecture
# compiles them for sm_107a: their torch ops link against the host launchers,
# and only the sm_107 targets launch them.
set(MINIMAX_M3_SM107_SRC
    minimaxM3Sm107/drafterRopeFp8Kv.cu
    minimaxM3Sm107/foldTail.cu
    minimaxM3Sm107/fullCtxReduce.cu
    minimaxM3Sm107/producerPw.cu
    minimaxM3Sm107/sampledAccept.cu
    minimaxM3Sm107/siluAndMul.cu
    minimaxM3Sm107/specOffsets.cu
    minimaxM3Sm107/stepPrologue.cu
    minimaxM3Sm107/swigluOai.cu
    minimaxM3Sm107Tp2/denseQkNormRopeFp8.cu
    minimaxM3Sm107Tp2/draftStep.cu
    minimaxM3Sm107Tp2/foldTail.cu
    minimaxM3Sm107Tp2/fullCtxReduce.cu
    minimaxM3Sm107Tp2/sampledAccept.cu
    minimaxM3Sm107Tp2/selectLong2.cu
    minimaxM3Sm107Tp4/denseQkNormRopeFp8.cu
    minimaxM3Sm107Tp4/draftStep.cu
    minimaxM3Sm107Tp4/sampledAccept.cu
    minimaxM3Sm107Tp4/selectLong2.cu
    minimaxM3Sm107Tp4/sparseDecodeLc4.cu
    minimaxM3Sm107Tp8/draftStep.cu
    minimaxM3Sm107Tp8/sampledAccept.cu
    minimaxM3Sm107Tp8/sparseDecodeLc8m.cu)
add_library(minimax_m3_sm107_src OBJECT ${MINIMAX_M3_SM107_SRC})
set_property(TARGET minimax_m3_sm107_src PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET minimax_m3_sm107_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS
                                                  ON)
target_include_directories(
  minimax_m3_sm107_src
  PRIVATE
    $<TARGET_PROPERTY:${INTERNAL_CUTLASS_KERNELS_TARGET},INTERFACE_INCLUDE_DIRECTORIES>
)
target_link_libraries(minimax_m3_sm107_src PRIVATE trtllm_gen_fmha_interface)
set(MINIMAX_M3_SM107_ARCHS ${CMAKE_CUDA_ARCHITECTURES})
list(FILTER MINIMAX_M3_SM107_ARCHS INCLUDE REGEX "^10[0-9]")
if(NOT MINIMAX_M3_SM107_ARCHS)
  set(MINIMAX_M3_SM107_ARCHS 107a-real)
endif()
set_property(TARGET minimax_m3_sm107_src PROPERTY CUDA_ARCHITECTURES
                                                  ${MINIMAX_M3_SM107_ARCHS})

if("103" IN_LIST CMAKE_CUDA_ARCHITECTURES_ORIG)
  add_library(dspark_attention_h8_src OBJECT
              dsparkAttentionH8/dsparkAttentionH8.cu)
  set_target_properties(dspark_attention_h8_src
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
  set_cuda_architectures(dspark_attention_h8_src 103)
endif()

# Compatibility archive: specialized object libraries have one compilation
# owner, and ordinary kernel families are selected through component libraries.
add_library(
  kernels_src STATIC
  $<TARGET_OBJECTS:minimax_m3_attn_src>
  $<TARGET_OBJECTS:minimax_m3_sm107_src>
  $<TARGET_OBJECTS:dspark_stage0_src>
  $<TARGET_OBJECTS:moe_dynamic_eplb_src>
  $<TARGET_OBJECTS:moe_sm103_lowm_src>
  $<TARGET_OBJECTS:marlin_src>
  $<TARGET_OBJECTS:causalConv1d_src>
  $<TARGET_OBJECTS:groupRmsNormKernels_src>
  $<TARGET_OBJECTS:dsv3_min_latency_kernels>
  $<TARGET_OBJECTS:llama4_min_latency_kernels>)
if(TARGET dspark_attention_h8_src)
  target_sources(kernels_src PRIVATE $<TARGET_OBJECTS:dspark_attention_h8_src>)
endif()
set_property(TARGET kernels_src PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET kernels_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
target_include_directories(
  kernels_src
  PUBLIC
    $<TARGET_PROPERTY:${INTERNAL_CUTLASS_KERNELS_TARGET},INTERFACE_INCLUDE_DIRECTORIES>
)
tllm_link_kernel_aggregate(kernels_src)
# Specialized backend objects also require SM89 in the aggregate device link.
add_cuda_architectures(kernels_src 89)

# The FP32 score addition must preserve subnormals.
if("103" IN_LIST CMAKE_CUDA_ARCHITECTURES_ORIG AND NOT FAST_MATH)
  add_library(dspark_markov_sm103_src OBJECT dsparkMarkovChain.cu)
  set_target_properties(dspark_markov_sm103_src
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
  set_cuda_architectures(dspark_markov_sm103_src 103)
  target_sources(kernels_src PRIVATE $<TARGET_OBJECTS:dspark_markov_sm103_src>)
endif()

include(kernelSourceOwnership.cmake)
get_property(
  kernel_targets
  DIRECTORY
  PROPERTY BUILDSYSTEM_TARGETS)
set(disabled_kernel_sources)
if(NOT ENABLE_MULTI_DEVICE)
  list(APPEND disabled_kernel_sources customAllReduceKernels.cu)
endif()
if(NOT TARGET dspark_attention_h8_src)
  list(APPEND disabled_kernel_sources dsparkAttentionH8/dsparkAttentionH8.cu)
endif()
if(NOT TARGET dspark_markov_sm103_src)
  list(APPEND disabled_kernel_sources dsparkMarkovChain.cu)
endif()
if(NOT TARGET tllm_kernel_fp8_block_gate_up)
  list(APPEND disabled_kernel_sources fp8BlockGateUp/fp8BlockGateUp.cu)
endif()
set(kernel_ownership_options)
if(disabled_kernel_sources)
  list(APPEND kernel_ownership_options DISABLED_SOURCES
       ${disabled_kernel_sources})
endif()
tllm_check_kernel_source_ownership(
  ${kernel_ownership_options}
  TARGETS
  ${kernel_targets}
  DELEGATED_DIRECTORIES
  cutlass_kernels
  contextFusedMultiHeadAttention
  decoderMaskedMultiheadAttention
  flashMLA
  trtllmGenKernels
  selectiveScan
  userbuffers
  fusedLayernormKernels
  fusedGatedRMSNormQuant
  mamba2MTPSSMCache
  kdaDecode
  kimiK3AttnRes
  mhcKernels
  compressorKernels
  fusedSampling
  csa2SparseContext
  csa2SparseDecode
  csa2Indexer
  csa2Sm103Kernels
  moe/loadBalance/dynamicEplb
  moe/cutlass=cutlass_kernels
  moe/trtllmGen
  moe/cuteDsl
  moe/sm103LowM)
