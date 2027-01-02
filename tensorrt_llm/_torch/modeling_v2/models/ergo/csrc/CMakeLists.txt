# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

add_modeling_v2_family(ergo)
if(NOT BUILD_DEEP_GEMM OR WIN32)
  return()
endif()

set(kernels_built FALSE)
foreach(layout dep8 dep16 dep32)
  add_modeling_v2_target(
    ergo ergo_mxfp4__sm_103__${layout}
    ARCHS 103a
    SOURCES *.cu *.cpp
    DEPS cuda_driver
    REQUIRES MULTI_DEVICE)

  set(kernels th_modeling_v2_ergo_ergo_mxfp4_sm_103_${layout}_kernels)
  if(TARGET ${kernels})
    FetchContent_GetProperties(deepgemm)
    target_include_directories(
      ${kernels} BEFORE
      PRIVATE "${deepgemm_SOURCE_DIR}/deep_gemm/include"
              "${deepgemm_SOURCE_DIR}/third-party/cutlass/include")
    set(kernels_built TRUE)
  endif()
endforeach()

# Each kernels target compiles both modified copies of this DeepGEMM kernel.
if(kernels_built)
  set(upstream
      "${deepgemm_SOURCE_DIR}/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh"
  )
  file(SHA256 "${upstream}" upstream_sha256)
  if(NOT upstream_sha256 STREQUAL
     "d6e0eefcaa8fc62c6917f5c681906bb83667f181c598143e28d019e30e36c2c7")
    message(
      FATAL_ERROR
        "${upstream} has sha256 ${upstream_sha256}. "
        "ergo/csrc/contextMegaMoe.cuh (DEP8) and ergo/csrc/decodeMegaMoe.cuh "
        "(DEP16, DEP32) are modified copies of its kernel: apply the changes "
        "that each file lists to the new kernel, then update the hash in both "
        "files and in ergo/csrc/CMakeLists.txt.")
  endif()
endif()
