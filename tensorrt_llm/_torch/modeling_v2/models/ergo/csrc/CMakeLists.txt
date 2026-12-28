# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

add_modeling_v2_family(ergo)
if(NOT BUILD_DEEP_GEMM OR WIN32)
  return()
endif()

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
  endif()
endforeach()

# The DEP8 kernels instantiate contextMegaMoe.cuh, a modified copy of this
# DeepGEMM kernel. A changed upstream header needs those changes again.
if(TARGET th_modeling_v2_ergo_ergo_mxfp4_sm_103_dep8_kernels)
  set(upstream
      "${deepgemm_SOURCE_DIR}/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh"
  )
  file(SHA256 "${upstream}" upstream_sha256)
  if(NOT upstream_sha256 STREQUAL
     "d6e0eefcaa8fc62c6917f5c681906bb83667f181c598143e28d019e30e36c2c7")
    message(
      FATAL_ERROR
        "${upstream} has sha256 ${upstream_sha256}. "
        "ergo/csrc/contextMegaMoe.cuh is a modified copy of its kernel: apply "
        "the changes that the file lists to the new kernel, then update the "
        "hash in both files.")
  endif()
endif()
