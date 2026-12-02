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

add_tllm_kernel_library(
  tllm_kernel_tensor_operations
  ON_DEMAND
  SOURCES
  convertReqIndexToGlobal.cu
  cumsumLastDim.cu
  lookupKernels.cu
  rotateRows.cu)

add_tllm_kernel_library(
  tllm_kernel_cache_indexing
  ON_DEMAND
  SOURCES
  deepseekV4BlockTable.cu
  indexerKCacheGather.cu
  indexerKCacheScatter.cu
  nvfp4MlaKvCacheGather.cu
  scatterKvSlots.cu)

add_tllm_kernel_library(
  tllm_kernel_indexer
  ON_DEMAND
  SOURCES
  indexerTopK.cu
  minimaxM3Fp8IndexerKernel.cu
  minimaxM3SelectBlocks.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_normalization
  ON_DEMAND
  SOURCES
  layernormKernels.cu
  deepseekV4QNormKernel.cu
  rmsNormFp4QuantKernels.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_activation_quantization
  ON_DEMAND
  SOURCES
  arcquantFP4.cu
  fp8PerTokenQuant/fp8_per_token_quant.cu
  fusedActivationQuant.cu
  fusedCatFp4.cu
  fusedCatFp8.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_dit
  ON_DEMAND
  SOURCES
  fusedAdaptiveLayerNormKernel.cu
  fusedDiTGateResidNormShiftScaleKernel.cu
  fusedDiTQKNormRopeKernel.cu
  fusedDiTQKNormRopeFp8Kernel.cu
  fusedDiTSplitNormKernel.cu
  fusedDiTSplitQKNormRopeKernel.cu
  fusedResidualNormQuantKernel.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_ulysses
  ON_DEMAND
  SOURCES
  ulyssesPermuteScatterKernel.cu
  ulyssesPostUnscatterKernel.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_attention_utilities
  ON_DEMAND
  SOURCES
  blockCausalLayout.cu
  buildRelativeAttentionBiasKernel.cu
  fusedQKNormRopeKernel.cu
  inverseRopeFp8QuantKernel.cu
  sageAttentionKernels.cu
  recoverFromRingAtten.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_communication
  ON_DEMAND
  SOURCES
  communicationKernels/MiniMaxReduceRMSKernel.cu
  communicationKernels/customLowPrecisionAllReduceKernels.cu
  communicationKernels/mnnvlAllreduceKernels.cu
  dwdpFabricGather.cu
  dwdpFabricGatherTma.cu
  helixAllToAll.cu
  helixKernels.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_moe_prepare
  ON_DEMAND
  SOURCES
  moe/communication/megaMoePrepareKernel.cu
  moe/communication/moeAllReduceFusionKernels.cu
  moe/communication/moeAlltoAllKernels.cu
  moe/communication/moeAlltoAllSentinel.cu
  moe/communication/moePrepareKernels.cu
  moe/utils/moeAlignKernels.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_moe_custom_routing
  ON_DEMAND
  SOURCES
  moe/routing/customMoeRoutingKernels.cu
  noAuxTcKernels.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_speculative_decoding
  ON_DEMAND
  SOURCES
  speculativeDecoding/chainSpeculativeSamplingKernels.cu
  speculativeDecoding/dynamicTreeKernels.cu
  speculativeDecoding/kvCacheUpdateKernels.cu
  speculativeDecoding/mtpKernels.cu
  speculativeDecoding/suffixAutomaton/suffixAutomatonKernels.cu)

add_tllm_kernel_library(
  tllm_kernel_recurrent
  ON_DEMAND
  SOURCES
  mambaConv1dKernels.cu
  lruKernel.cu
  gdnVerifyKernels.cu
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(tllm_kernel_stream ON_DEMAND SOURCES delayStream.cu
                        globalTimerKernel.cu)

add_tllm_kernel_library(tllm_kernel_qserve_gemm ON_DEMAND SOURCES
                        qserveGemmPerChannel.cu qserveGemmPerGroup.cu)

add_tllm_kernel_library(
  tllm_kernel_cuda_core_gemm_nvfp4
  ON_DEMAND
  SOURCES
  cudaCoreGemm/cudaCoreGemmNVFP4.cu
  PUBLIC_LINK_LIBRARIES
  tllm::kernel_cutlass_headers
  LINK_LIBRARIES
  tllm::common_environment)

add_tllm_kernel_library(
  tllm_kernel_grouped_gemm
  ON_DEMAND
  SOURCES
  cuda_graph_grouped_gemm.cu
  PUBLIC_LINK_LIBRARIES
  tllm::kernel_cutlass_headers
  LINK_LIBRARIES
  tllm::kernel_lora
  torch_cpu
  c10)

add_tllm_kernel_library(
  tllm_kernel_tiny_gemm
  ON_DEMAND
  SOURCES
  tinygemm2/tinygemm2_cuda.cu
  LINK_LIBRARIES
  torch_cpu
  c10
  c10_cuda
  CUDA::cuda_driver)

add_tllm_kernel_library(
  tllm_kernel_minimax_m3
  ON_DEMAND
  SOURCES
  minimaxM3/draftStep.cu
  minimaxM3/mcAllreduceNorm.cu
  minimaxM3/msaKvUpdate.cu
  minimaxM3/mxfp8LowMGemm.cu
  minimaxM3/producerPw.cu
  minimaxM3/routerGemv.cu
  minimaxM3/sampledAccept.cu
  minimaxM3/selectLong.cu
  minimaxM3/shardAccept.cu
  minimaxM3/sparseDecodeLc.cu
  minimaxM3/specTail.cu
  minimaxM3/stepInputsScatter.cu
  minimaxM3/targetHead.cu
  minimaxM3Tp8/fusedScoreSelect.cu
  minimaxM3Tp8/sparseDecodeLc8.cu
  LINK_LIBRARIES
  tllm::common_environment
  CUDA::cuda_driver)

add_tllm_kernel_library(tllm_kernel_lm_head_argmax ON_DEMAND SOURCES
                        lmHeadArgmax/lmHeadArgmax.cu)
