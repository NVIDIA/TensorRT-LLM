# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

add_modeling_v2_family(ergo)
if(NOT BUILD_DEEP_GEMM OR WIN32)
  return()
endif()

foreach(layout dep8 dep16)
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
