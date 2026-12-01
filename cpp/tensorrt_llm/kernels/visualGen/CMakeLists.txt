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

# VisualGen Modeling V2 kernels (tensorrt_llm/_torch/visual_gen/modeling_v2):
#
# * catalog/gemm: model-agnostic NVFP4 GEMMs with fused epilogues (QKV -> QK
#   RMSNorm + RoPE -> E4M3, gate_up -> SwiGLU -> NVFP4).
# * catalog/fmha: the FP8 attention launcher. It is not built here but with the
#   generated sm_120 context FMHA kernels
#   (contextFusedMultiHeadAttention/CMakeLists.txt), whose headers it uses.
# * flux3: the FLUX.3 family's GEMMs (paired residual tail, FP8 row-wise GEMM,
#   adaLN + NVFP4 head).
#
# Every kernel runs on SM120/121 only, so the library is built for the sm_120
# family; a build without it compiles placeholders that throw when called.
add_library(
  visual_gen_kernels_src OBJECT
  catalog/gemm/qkvEpiFp8Sm120.cu catalog/gemm/gateUpSwigluNvfp4Sm120.cu
  flux3/flux3PairResidualSm120.cu flux3/flux3Fp8RowwiseGemmSm120.cu
  flux3/flux3AdalnNvfp4Sm120.cu)
set_property(TARGET visual_gen_kernels_src PROPERTY POSITION_INDEPENDENT_CODE
                                                    ON)
set_property(TARGET visual_gen_kernels_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS
                                                    ON)
target_include_directories(
  visual_gen_kernels_src
  PRIVATE
    $<TARGET_PROPERTY:${INTERNAL_CUTLASS_KERNELS_TARGET},INTERFACE_INCLUDE_DIRECTORIES>
)
set_cuda_architectures(visual_gen_kernels_src 120f)
# The CUTLASS GEMMs wait on their PDL predecessor (grid dependency control).
target_compile_options(visual_gen_kernels_src
                       PRIVATE "-DCUTLASS_ENABLE_GDC_FOR_SM100=1")
# Math flags per source, which the bitwise outputs require: --use_fast_math for
# the CUTLASS GEMMs (their epilogues pin the rounding-sensitive arithmetic with
# PTX; the plain fp32 products left, BF16(alpha * acc) in the pair and QKV
# epilogues and the FP8 row-wise EVT multiplies, are the ftz forms under fast
# math), and IEEE fp32 (--fmad=false --prec-div=true --prec-sqrt=true
# --ftz=false) for the adaLN kernel, which also pins every fp32 op with PTX.
set_source_files_properties(
  catalog/gemm/qkvEpiFp8Sm120.cu catalog/gemm/gateUpSwigluNvfp4Sm120.cu
  flux3/flux3PairResidualSm120.cu flux3/flux3Fp8RowwiseGemmSm120.cu
  PROPERTIES COMPILE_OPTIONS "--use_fast_math")
set_source_files_properties(
  flux3/flux3AdalnNvfp4Sm120.cu
  PROPERTIES COMPILE_OPTIONS
             "--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false")
if(NOT WIN32)
  target_compile_options(
    visual_gen_kernels_src
    PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-psabi>)
endif()
