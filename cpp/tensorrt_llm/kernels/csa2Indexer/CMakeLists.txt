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

add_library(
  csa2_indexer_sm103_src OBJECT
  csa2IndexerBlockSelect.cu csa2IndexerKernels.cu csa2IndexerReindexSelect.cu
  csa2IndexerStage.cu gb3CandBucketedTopk.cu fp4PagedSparseMqaLogits.cu)

# These kernels use SM100-family PTX (tcgen05 block-scaled MXFP4 MMA, cluster
# DSMEM histograms, TMA bulk copy with L2::evict_first, and 256-bit v8.u32
# L2::128B loads) and are currently tuned and validated exclusively for SM103
# (GB300). Build for sm_103a when requested; otherwise compile trapping
# placeholders and isSupported() returns false.
set_cuda_architectures(csa2_indexer_sm103_src 103)

set_property(TARGET csa2_indexer_sm103_src PROPERTY POSITION_INDEPENDENT_CODE
                                                    ON)
set_property(TARGET csa2_indexer_sm103_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS
                                                    ON)
target_compile_options(
  csa2_indexer_sm103_src
  PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

if(BUILD_DEEP_GEMM)
  set(deepgemm_src "${CMAKE_BINARY_DIR}/_deps/deepgemm-src")
  set_source_files_properties(
    fp4PagedSparseMqaLogits.cu
    PROPERTIES
      COMPILE_DEFINITIONS TRTLLM_CSA2_SPARSE_MQA
      INCLUDE_DIRECTORIES
      "${deepgemm_src}/deep_gemm/include;${deepgemm_src}/third-party/cutlass/include"
  )
endif()
