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

# Native codec of the trtllm.engine.v1 wire, built from its own directory
add_subdirectory(${TRT_LLM_ROOT_DIR}/tensorrt_llm/executor/native engine_wire)

# Lock-free direct rank-0 gRPC ring bridge (pure C++20, no protobuf/gRPC dep)
set(DIRECT_RING_SOURCES
    ${TRT_LLM_ROOT_DIR}/tensorrt_llm/executor/native/direct_grpc/ringBridge.cpp)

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
    ${DIRECT_RING_SOURCES}
    ${ENGINE_WIRE_SOURCES}
    executor/bindings.cpp
    executor/executorConfig.cpp
    executor/request.cpp
    genHost/genHost.cpp
    kvCacheCompression/bindings.cpp
    process_group/bindings.cpp
    runtime/bindings.cpp
    runtime/hostfunc.cpp
    runtime/moeBindings.cpp
    specHost/specHost.cpp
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

target_include_directories(
  ${TRTLLM_NB_MODULE} PRIVATE ${TRT_LLM_ROOT_DIR}/tensorrt_llm/executor/native)

if(ENABLE_NANOBIND_PROFILING)
  file(STRINGS "${nanobind_SOURCE_DIR}/src/nb_func.cpp" TRTLLM_NB_HOOK
       REGEX "vectorcall = nb_observed_dispatch<")
  file(STRINGS "${nanobind_SOURCE_DIR}/src/common.cpp" TRTLLM_NB_PROPERTY_HOOK
       REGEX "^# *include NB_PROPERTY_OBSERVER_HEADER")
  if(NOT TRTLLM_NB_HOOK OR NOT TRTLLM_NB_PROPERTY_HOOK)
    message(
      FATAL_ERROR
        "ENABLE_NANOBIND_PROFILING requires the nanobind profiler patch; apply 3rdparty/patches/nanobind_pytorch_profiler.patch to the nanobind source override"
    )
  endif()
  set(TRTLLM_NB_PROFILING_RUNTIME nanobind-trtllm-profiled-static)
  nanobind_build_library(${TRTLLM_NB_PROFILING_RUNTIME})
  # Keep the default runtime unprofiled for other modules, including the
  # transfer agent.
  get_target_property(TRTLLM_NB_LINK_LIBRARIES ${TRTLLM_NB_MODULE}
                      LINK_LIBRARIES)
  list(FIND TRTLLM_NB_LINK_LIBRARIES "nanobind-static"
       TRTLLM_NB_DEFAULT_RUNTIME_INDEX)
  if(TRTLLM_NB_DEFAULT_RUNTIME_INDEX EQUAL -1)
    message(
      FATAL_ERROR
        "ENABLE_NANOBIND_PROFILING requires the bindings module to link nanobind-static; unsupported nanobind runtime"
    )
  endif()
  list(TRANSFORM TRTLLM_NB_LINK_LIBRARIES
       REPLACE "^nanobind-static$" "${TRTLLM_NB_PROFILING_RUNTIME}")
  set_property(TARGET ${TRTLLM_NB_MODULE}
               PROPERTY LINK_LIBRARIES "${TRTLLM_NB_LINK_LIBRARIES}")
  target_compile_features(${TRTLLM_NB_PROFILING_RUNTIME} PRIVATE cxx_std_20)
  target_sources(${TRTLLM_NB_PROFILING_RUNTIME} PRIVATE common/callObserver.cpp)
  target_compile_definitions(
    ${TRTLLM_NB_PROFILING_RUNTIME}
    PRIVATE NB_CALL_OBSERVER_HEADER="observedDispatch.h"
            NB_PROPERTY_OBSERVER_HEADER="callObserver.h"
            NB_NAME_PROPERTY_ACCESSORS)
  target_compile_definitions(${TRTLLM_NB_MODULE}
                             PRIVATE NB_NAME_PROPERTY_ACCESSORS)
  target_include_directories(
    ${TRTLLM_NB_PROFILING_RUNTIME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/common"
                                           "${nanobind_SOURCE_DIR}/src")
  target_include_directories(
    ${TRTLLM_NB_PROFILING_RUNTIME} PRIVATE ${PROJECT_SOURCE_DIR}/include
                                           ${TORCH_INCLUDE_DIRS})
  target_include_directories(${TRTLLM_NB_PROFILING_RUNTIME} SYSTEM
                             PRIVATE "${json_SOURCE_DIR}/include")
  # The final consumer supplies the profiler implementation. The bindings module
  # links the shared core; profilerTest links tllm::common_profiler_metadata.
  target_link_libraries(${TRTLLM_NB_PROFILING_RUNTIME}
                        PRIVATE ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIB})
endif()

# Override nanobind's default -Os with -O3 for host hot-loop bindings in
# non-Debug builds.
if(NOT MSVC)
  set_source_files_properties(
    specHost/specHost.cpp PROPERTIES COMPILE_OPTIONS
                                     "$<$<NOT:$<CONFIG:Debug>>:-O3>")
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
# protobuf::libprotobuf; ENGINE_WIRE_LINK_LIBRARIES adds grpc++_unsecure when
# TRTLLM_ENABLE_ENGINE_GRPC is enabled.
target_link_libraries(${TRTLLM_NB_MODULE} PRIVATE ${ENGINE_WIRE_LINK_LIBRARIES})
if(UNIX AND NOT APPLE)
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
target_link_libraries(
  ${TRTLLM_NB_MODULE} PRIVATE tllm::kernel_communication tllm::kernel_stream
                              tllm::kernel_speculative_decoding)
target_compile_definitions(
  ${TRTLLM_NB_MODULE}
  PUBLIC TRTLLM_NB_MODULE=${TRTLLM_NB_MODULE} PYBIND11_DETAILED_ERROR_MESSAGES=1
  PRIVATE TRTLLM_ENABLE_NCCL_PROFILING=$<BOOL:${ENABLE_NCCL_PROFILING}>
          TRTLLM_ENABLE_NANOBIND_PROFILING=$<BOOL:${ENABLE_NANOBIND_PROFILING}>)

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
