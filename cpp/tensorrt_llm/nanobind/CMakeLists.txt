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
set(TRTLLM_NB_MODULE bindings)
set(TRTLLM_NB_MODULE
    ${TRTLLM_NB_MODULE}
    PARENT_SCOPE)

# Native codec of the trtllm.engine.v1 wire and rank-0 Engine gRPC service,
# built from their own directory
add_subdirectory(${TRT_LLM_ROOT_DIR}/tensorrt_llm/executor/native engine_wire)

set(SRCS
    batch_manager/algorithms.cpp
    batch_manager/bindings.cpp
    batch_manager/cacheTransceiver.cpp
    batch_manager/kvCacheConnector.cpp
    batch_manager/kvCacheManager.cpp
    batch_manager/kvCacheManagerV2Utils.cpp
    batch_manager/kvCacheManagerV2.cpp
    common/tllmExceptions.cpp
    csa2HostPrep/csa2HostPrep.cpp
    ${ENGINE_WIRE_SOURCES}
    executor/bindings.cpp
    executor/executorConfig.cpp
    executor/request.cpp
    kvCacheCompression/bindings.cpp
    process_group/bindings.cpp
    runtime/bindings.cpp
    runtime/hostfunc.cpp
    runtime/moeBindings.cpp
    suffixAutomaton/bindings.cpp
    testing/kvCacheManagerTestUtilBinding.cpp
    userbuffers/bindings.cpp
    thop/bindings.cpp
    visual_gen/coordinatorWatchdog.cpp
    bindings.cpp)

include_directories(${PROJECT_SOURCE_DIR}/include)

# KV Cache Manager V2 include directory (global, needed during compilation of
# SRCS) NOTE: PROJECT_SOURCE_DIR = cpp/ (build_wheel.py passes cpp/ as -S), so
# batch_manager is one level down and the vendored SHA-256 is at
# tensorrt_llm/common/sha256.
set(KV_CACHE_MANAGER_V2_INCLUDE
    ${PROJECT_SOURCE_DIR}/tensorrt_llm/batch_manager)
include_directories(${KV_CACHE_MANAGER_V2_INCLUDE}
                    ${PROJECT_SOURCE_DIR}/tensorrt_llm/common/sha256)

# NOSTRIP: Disable stripping for BOLT compatibility (requires --emit-relocs)
if(ENABLE_BOLT_COMPATIBLE)
  nanobind_add_module(${TRTLLM_NB_MODULE} NOSTRIP ${SRCS})
else()
  nanobind_add_module(${TRTLLM_NB_MODULE} ${SRCS})
endif()

# SHA-256 symbols are provided by tllm_kv_cache through the shared library. Its
# headers are needed when compiling kvCacheManagerV2.cpp.
target_include_directories(
  ${TRTLLM_NB_MODULE} PRIVATE ${PROJECT_SOURCE_DIR}/tensorrt_llm/common/sha256)
target_include_directories(${TRTLLM_NB_MODULE}
                           PRIVATE ${TRTLLM_FMHA_PARAMS_GENERATED_INCLUDE_DIR})
target_include_directories(${TRTLLM_NB_MODULE}
                           PRIVATE ${ENGINE_WIRE_INCLUDE_DIRS})
add_dependencies(${TRTLLM_NB_MODULE} engine_wire_proto)
# protobuf's own target: PyTorch's CMake package can define
# protobuf::libprotobuf
target_link_libraries(${TRTLLM_NB_MODULE} PRIVATE libprotobuf grpc++_unsecure)
if(NOT WIN32)
  # Statically linked archives (gRPC, protobuf, abseil, c-ares, re2, upb, zlib,
  # utf8_range) can export symbols via explicit visibility("default") attributes
  # or assembly; keep all archive symbols hidden inside the extension module so
  # they never interpose with grpcio, google.protobuf, or torch in the same
  # Python process.
  target_link_options(${TRTLLM_NB_MODULE} PRIVATE "LINKER:--exclude-libs,ALL")
endif()
set_property(TARGET ${TRTLLM_NB_MODULE} PROPERTY POSITION_INDEPENDENT_CODE ON)

target_link_directories(${TRTLLM_NB_MODULE} PUBLIC
                        "${TORCH_INSTALL_PREFIX}/lib")

if(ENABLE_NVSHMEM)
  target_link_libraries(${TRTLLM_NB_MODULE} PUBLIC nvshmem::nvshmem_host
                                                   nvshmem::nvshmem_device)
endif()

target_link_libraries(
  ${TRTLLM_NB_MODULE}
  PUBLIC ${SHARED_TARGET}
         ${Python3_LIBRARIES}
         ${TORCH_LIBRARIES}
         Threads::Threads
         torch_python
         ${CUDA_DRV_LIB}
         th_common
         pg_utils)
target_compile_definitions(
  ${TRTLLM_NB_MODULE} PUBLIC TRTLLM_NB_MODULE=${TRTLLM_NB_MODULE}
                             PYBIND11_DETAILED_ERROR_MESSAGES=1)

if(NOT WIN32)
  set(TRTLLM_NB_MODULE_RPATH_LIST
      "$ORIGIN/libs" # TRTLLM libraries
      "$ORIGIN/../../.." # Shared libraries under $PREFIX/lib
      "$ORIGIN/../nvidia/nccl/lib" # NCCL libraries
  )
  set_target_properties(${TRTLLM_NB_MODULE}
                        PROPERTIES BUILD_RPATH "${TRTLLM_NB_MODULE_RPATH_LIST}")
  set_target_properties(
    ${TRTLLM_NB_MODULE} PROPERTIES LINK_FLAGS
                                   "${AS_NEEDED_FLAG} ${UNDEFINED_FLAG}")
endif()

# Build transfer_agent_binding when building bindings (if NIXL is enabled)
if(TARGET ${TRANSFER_AGENT_BINDING_TARGET})
  add_dependencies(${TRTLLM_NB_MODULE} ${TRANSFER_AGENT_BINDING_TARGET})
endif()
