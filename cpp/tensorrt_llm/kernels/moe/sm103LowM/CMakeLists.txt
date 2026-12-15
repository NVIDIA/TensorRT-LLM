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

if("103" IN_LIST CMAKE_CUDA_ARCHITECTURES_ORIG)
  # Preserve IEEE expf/log1pf rounding in route-quant when FAST_MATH=ON.
  string(REPLACE "--use_fast_math" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
  add_library(
    moe_sm103_lowm_src OBJECT
    sm103LowMMoeFc1.cu sm103LowMMoeFc2.cu sm103LowMRouteQuant.cu
    sm103FastSharedFc1.cu sm103FastSharedFc2.cu)
  if(NOT FAST_MATH)
    target_sources(moe_sm103_lowm_src PRIVATE sm103DraftMoe.cu)
  endif()
  # These kernels emit sm_103a-specific tcgen05/TMA/NVFP4 PTX and are built only
  # for 103a-real.
  set_cuda_architectures(moe_sm103_lowm_src 103)
  set_property(TARGET moe_sm103_lowm_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS
                                                  ON)
else()
  add_library(moe_sm103_lowm_src OBJECT sm103LowMMoePlaceholder.cpp)
  message(
    STATUS
      "SM103 Low-M MoE kernels disabled: SM103 was not requested in CMAKE_CUDA_ARCHITECTURES"
  )
endif()

set_property(TARGET moe_sm103_lowm_src PROPERTY POSITION_INDEPENDENT_CODE ON)
