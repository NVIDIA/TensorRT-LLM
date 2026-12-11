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

# The KV round trip return path engine (disaggregated serving,
# TRTLLM_KV_ROUND_TRIP=1). Plain C++ against the CUDA driver API with no device
# code, so no CUDA architectures. It exports a C ABI that
# tensorrt_llm/_torch/disaggregation/native/kv_round_trip/ return_path_native.py
# opens with ctypes from tensorrt_llm/libs/ (scripts/build_wheel.py installs it
# there). libzmq is opened with dlopen at run time, not linked.
set(KV_ROUND_TRIP_RETURN_TARGET tensorrt_llm_kv_round_trip_return)

find_package(Threads REQUIRED)

add_library(${KV_ROUND_TRIP_RETURN_TARGET} SHARED returnPathEngine.cpp)
set_target_properties(
  ${KV_ROUND_TRIP_RETURN_TARGET}
  PROPERTIES CXX_STANDARD "17" CXX_STANDARD_REQUIRED "YES" CXX_EXTENSIONS "NO"
             POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(${KV_ROUND_TRIP_RETURN_TARGET}
                           PRIVATE RETURN_PATH_WITH_CUDA)
target_link_libraries(
  ${KV_ROUND_TRIP_RETURN_TARGET} PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS}
                                         Threads::Threads)
