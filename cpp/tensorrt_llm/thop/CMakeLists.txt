# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION &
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

if(NOT WIN32)
  # additional warnings
  #
  # Ignore overloaded-virtual warning. We intentionally change parameters of
  # some methods in derived class.
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
  if(WARNING_IS_ERROR)
    message(STATUS "Treating warnings as errors in GCC compilation")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror")
  endif()
else() # Windows
  # warning level 4
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4")
endif()

add_library(th_utils STATIC thUtils.cpp)
# Shared-library consumers must explicitly link ${SHARED_TARGET} before the
# transitive static components of tllm::torch_utils to share its logger and
# driver-wrapper singletons (see cmake/modules/modeling_v2.cmake).
add_library(tllm::torch_utils ALIAS th_utils)
# Torch headers require C++20 reversed operator== synthesis.
target_compile_features(th_utils PUBLIC cxx_std_20)
set_property(TARGET th_utils PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(th_utils PUBLIC tllm::runtime_buffers ${TORCH_LIBRARIES}
                                      Python3::Python)

function(add_th_common_family target)
  add_library(${target} OBJECT ${ARGN})
  set_property(TARGET ${target} PROPERTY POSITION_INDEPENDENT_CODE ON)
  set_target_properties(${target} PROPERTIES CXX_STANDARD 20
                                             CXX_STANDARD_REQUIRED ON)
  target_link_libraries(
    ${target} PRIVATE ${TORCH_LIBRARIES} th_utils ${Python3_LIBRARIES}
                      ${SHARED_TARGET} pg_utils)
endfunction()

add_th_common_family(
  th_common_attention
  mlaPreprocessOp.cpp
  attentionOp.cpp
  phasedFmha.cpp
  fmhaPackMaskOp.cpp
  deepseekV4BlockTableOp.cpp
  inverseRopeFp8QuantOp.cpp
  kdaDecodeOp.cpp
  attnResOp.cpp
  fusedQKNormRopeOp.cpp
  IndexerKCacheGatherOp.cpp
  IndexerKCacheScatterOp.cpp
  IndexerTopKOp.cpp
  sparseKvCacheCompactOp.cpp
  mlaRopeInplaceOp.cpp
  relativeAttentionBiasOp.cpp
  dsv3RopeOp.cpp
  convertReqIndexToGlobalOp.cpp
  nvfp4MlaKvCacheGatherOp.cpp
  pagedFp8ContextFmhaOp.cpp
  trtllmGenQKVProcessOp.cpp
  csa2SparseContextOp.cpp
  csa2SparseDecodeOp.cpp
  csa2IndexerOp.cpp
  csa2Sm103Op.cpp)
target_include_directories(th_common_attention
                           PRIVATE ${TRTLLM_FMHA_PARAMS_GENERATED_INCLUDE_DIR})
# pagedFp8ContextFmhaOp.cpp includes the trtllm-gen FMHA runner headers (see
# th_common_visual_gen below).
target_link_libraries(th_common_attention PRIVATE trtllm_gen_fmha_interface)

# MiniMax-M3 torch ops live in minimaxM3/; that directory adds them to
# th_common_attention with target_sources() so the list stays next to the files.
add_subdirectory(minimaxM3)

add_th_common_family(
  th_common_gemm_quant
  cutlassScaledMM.cpp
  cublasScaledMM.cpp
  cublasFp4ScaledMM.cpp
  cudaNvfp4MM.cpp
  marlinNvfp4MM.cpp
  marlinRepack.cpp
  cudaScaledMM.cpp
  fp8Op.cpp
  fp8PerTensorScalingTrtllmGenGemm.cpp
  fp4Op.cpp
  fp4Gemm.cpp
  fp4GemmTrtllmGen.cpp
  fp8BatchedGemmTrtllmGen.cpp
  fp4Quantize.cpp
  fp4BatchedQuantize.cpp
  fp4xFp8GemmTrtllmGen.cpp
  fp8BlockScalingGemm.cpp
  fp8RowwiseGemm.cpp
  fp8Quantize.cpp
  dsv3FusedAGemmOp.cpp
  deepseekV4QNormOp.cpp
  fusedAddRMSNormQuant.cpp
  fusedActivationQuant.cpp
  fusedGatedRMSNormQuant.cpp
  rmsNormFp4Quant.cpp
  groupRmsNormOp.cpp
  mxFp8Quantize.cpp
  mxfp8Gemm.cpp
  fusedCatFp4Op.cpp
  fusedCatFp8Op.cpp
  weightOnlyQuantGemm.cpp
  weightOnlyQuantOp.cpp
  finegrained_mixed_dtype_gemm_thop.cpp
  lmHeadArgmaxOp.cpp
  tinygemm2.cpp)

# TODO: th_common_moe does not compile with USING_OSS_CUTLASS_MOE_GEMM=OFF
# because moe/utils/moeUtilOp.cpp depends on OSS-specific MoE utility types and
# function signatures.
add_th_common_family(th_common_moe fusedTopkSoftmax.cpp llama4MinLatency.cpp
                     noAuxTcOp.cpp dsv3RouterGemmOp.cpp)

# MoE torch ops live in moe/<backend|role>/; that directory adds them to
# th_common_moe with target_sources() so the list stays next to the files.
add_subdirectory(moe)

add_th_common_family(
  th_common_distributed
  allgatherOp.cpp
  allreduceOp.cpp
  alltoallOp.cpp
  asyncUlyssesOp.cpp
  ulyssesPostUnscatterOp.cpp
  ulyssesPermuteScatterOp.cpp
  helixPostProcessOp.cpp
  ncclCommunicatorOp.cpp
  nativeMemoryOp.cpp
  allocateOutput.cpp
  reducescatterOp.cpp
  localityDomainAllocator.cpp
  nodeWake.cpp
  userbuffersFinalizeOp.cpp
  userbuffersTensor.cpp
  virtualMemoryAllocator.cpp
  fusedGemmAllreduceOp.cpp
  dwdpFabricGatherOp.cpp)
target_compile_definitions(
  th_common_distributed
  PRIVATE TRTLLM_ENABLE_NCCL_PROFILING=$<BOOL:${ENABLE_NCCL_PROFILING}>)

add_th_common_family(
  th_common_sequence causalConv1dOp.cpp gdnVerifyOp.cpp mambaConv1dOp.cpp
  mamba2MTPSSMCacheOp.cpp selectiveScanOp.cpp)

add_th_common_family(
  th_common_visual_gen
  fusedAdaptiveLayerNormOp.cpp
  fusedDiTQKNormRopeOp.cpp
  fusedDiTSplitQKNormRopeOp.cpp
  fusedDiTSplitNormOp.cpp
  fusedDiTGateResidNormShiftScaleOp.cpp
  sageQuantizeOp.cpp
  blockCausalLayoutOp.cpp
  rotateRowsOp.cpp
  scatterKvSlotsOp.cpp
  denseFp8FmhaOp.cpp
  fusedDiTQKNormRopeFp8Op.cpp
  fusedResidualNormQuantOp.cpp)
# denseFp8FmhaOp.cpp includes the trtllm-gen FMHA runner headers; the interface
# target carries the compile definitions those headers need to match the
# library's struct layouts.
target_link_libraries(th_common_visual_gen PRIVATE trtllm_gen_fmha_interface)

add_th_common_family(
  th_common_decoding
  logitsBitmaskOp.cpp
  parallelDecodeKVCacheUpdateOp.cpp
  specDecOp.cpp
  fusedSamplingOp.cpp
  chainSpeculativeSamplingOp.cpp
  dynamicTreeOp.cpp
  loraOp.cpp
  inplaceSliceCopyOp.cpp
  globaltimerStampOp.cpp
  mhcOp.cpp
  compressorOp.cpp)

# NIQL's cross-node tier (niql/, vendored from a pinned NIQL snapshot; see
# niql/NIQL_VERSION) for idle notification's remote followers, which call it
# through ctypes (tensorrt_llm/_torch/pyexecutor/remote_wake.py). libibverbs is
# loaded with dlopen at runtime, so th_common gains no link dependency. Without
# infiniband/verbs.h at build time only niql_remote's TCP transport is built,
# and remote followers use their own sockets instead of RDMA.
set(TH_COMMON_NIQL_OBJECTS)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  include(CheckIncludeFile)
  check_include_file("infiniband/verbs.h" TRTLLM_HAVE_INFINIBAND_VERBS_H)
  add_library(
    th_common_niql OBJECT
    niql/src/niql_lib.c
    niql/src/niql_os.c
    niql/src/niql_remote.c
    niql/src/niql_remote_sys.c
    niql/src/niql_remote_verbs.c
    niql/src/niql_wake_group.c
    niql/src/niql_pair.c
    niql/src/niql_slice.c)
  set_target_properties(
    th_common_niql
    PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_VISIBILITY_PRESET hidden
               POSITION_INDEPENDENT_CODE ON)
  target_include_directories(th_common_niql PRIVATE niql/include)
  target_compile_definitions(
    th_common_niql
    PRIVATE NIQL_STATS=1 NIQL_STATS_TIME=0
            NIQL_REMOTE_HAVE_VERBS=$<BOOL:${TRTLLM_HAVE_INFINIBAND_VERBS_H}>)
  set(TH_COMMON_NIQL_OBJECTS $<TARGET_OBJECTS:th_common_niql>)
endif()

add_library(
  th_common SHARED
  $<TARGET_OBJECTS:th_common_attention>
  $<TARGET_OBJECTS:th_common_gemm_quant>
  $<TARGET_OBJECTS:th_common_moe>
  $<TARGET_OBJECTS:th_common_distributed>
  $<TARGET_OBJECTS:th_common_sequence>
  $<TARGET_OBJECTS:th_common_visual_gen>
  $<TARGET_OBJECTS:th_common_decoding>
  ${TH_COMMON_NIQL_OBJECTS})
tllm_localize_cutlass_runtime_helpers(th_common)
include(tllm_cubin_archive)
tllm_configure_cubin_lrodata_layout(th_common)
set_property(TARGET th_common PROPERTY POSITION_INDEPENDENT_CODE ON)
set_target_properties(th_common PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED
                                                           ON)
target_link_libraries(
  th_common PRIVATE ${TORCH_LIBRARIES} th_utils ${Python3_LIBRARIES}
                    ${SHARED_TARGET} pg_utils ${CMAKE_DL_LIBS})

if(BUILD_DEEP_GEMM)
  target_compile_definitions(th_common_decoding
                             PRIVATE TRTLLM_MHC_ENABLE_FUSED_HC)
  target_compile_definitions(th_common PRIVATE TRTLLM_MHC_ENABLE_FUSED_HC)
endif()

if(USING_OSS_CUTLASS_LOW_LATENCY_GEMM)
  target_compile_definitions(th_common_gemm_quant
                             PRIVATE "USING_OSS_CUTLASS_LOW_LATENCY_GEMM")
  target_compile_definitions(th_common
                             PUBLIC "USING_OSS_CUTLASS_LOW_LATENCY_GEMM")
endif()

if(USING_OSS_CUTLASS_FP4_GEMM)
  target_compile_definitions(th_common_gemm_quant
                             PRIVATE USING_OSS_CUTLASS_FP4_GEMM)
  target_compile_definitions(th_common PUBLIC USING_OSS_CUTLASS_FP4_GEMM)
endif()

if(USING_OSS_CUTLASS_MOE_GEMM)
  target_compile_definitions(th_common_moe PRIVATE USING_OSS_CUTLASS_MOE_GEMM)
  target_compile_definitions(th_common PUBLIC USING_OSS_CUTLASS_MOE_GEMM)
endif()

if(ENABLE_CUBLASLT_FP4_GEMM)
  target_link_libraries(th_common PRIVATE ${CUBLASLT_LIB})
endif()

if(ENABLE_MULTI_DEVICE)
  target_include_directories(th_common_distributed
                             PRIVATE ${MPI_C_INCLUDE_DIRS})
  target_include_directories(th_common PUBLIC ${MPI_C_INCLUDE_DIRS})
  target_link_libraries(th_common PRIVATE ${MPI_C_LIBRARIES} ${NCCL_LIB})
endif()

if(NOT WIN32)
  set_target_properties(
    th_common PROPERTIES BUILD_RPATH "$ORIGIN;$ORIGIN/../../nvidia/nccl/lib")
  set_target_properties(
    th_common PROPERTIES LINK_FLAGS "${AS_NEEDED_FLAG} ${UNDEFINED_FLAG}")
else()
  target_link_libraries(th_common PRIVATE context_attention_src)
endif()
