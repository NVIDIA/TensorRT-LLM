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

# Build UCX data transceiver as shared library for runtime symbol loading, to
# make UCX on-demand runtime dependency.
if(ENABLE_UCX)
  find_package(ucx REQUIRED)
  find_package(ucxx REQUIRED)
  find_package(Torch REQUIRED)

  include_directories(SYSTEM ${CMAKE_BINARY_DIR}/_deps/cppzmq-src)

  # Find and link ZMQ
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(ZMQ REQUIRED libzmq)
  # Add the NIXL wrapper target

  add_library(${UCX_WRAPPER_TARGET} SHARED connection.cpp
                                           ucxCacheCommunicator.cpp)
  set_target_properties(
    ${UCX_WRAPPER_TARGET}
    PROPERTIES CXX_STANDARD "20" CXX_STANDARD_REQUIRED "YES"
               CXX_EXTENSIONS "NO" POSITION_INDEPENDENT_CODE ON)

  set_property(TARGET ${UCX_WRAPPER_TARGET} PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS
                                                     ON)
  set(TOP_LEVEL_DIR "${PROJECT_SOURCE_DIR}/..")
  target_compile_definitions(${UCX_WRAPPER_TARGET}
                             PUBLIC TOP_LEVEL_DIR="${TOP_LEVEL_DIR}")

  target_include_directories(${UCX_WRAPPER_TARGET}
                             PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_include_directories(${UCX_WRAPPER_TARGET} PRIVATE ${ZMQ_INCLUDE_DIRS})

  target_link_libraries(${UCX_WRAPPER_TARGET}
                        PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,ucxx::ucxx>)
  target_link_libraries(${UCX_WRAPPER_TARGET} PUBLIC ucxx::ucxx ucx::ucs)
  target_link_libraries(${UCX_WRAPPER_TARGET} PUBLIC ${CUDA_RT_LIB})
  target_link_libraries(${UCX_WRAPPER_TARGET} PRIVATE ${ZMQ_LIBRARIES})
  target_link_libraries(
    ${UCX_WRAPPER_TARGET}
    PRIVATE tllm::common_cuda
            tllm::common_environment
            tllm::runtime_distributed
            tllm::executor_socket_serialization
            pg_utils
            ${Python3_LIBRARIES}
            Threads::Threads)
endif()
