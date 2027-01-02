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

# Native codec of the trtllm.engine.v1 wire, compiled into the bindings module
# as tensorrt_llm.bindings.internal.engine_wire. The eight contract protos under
# contracts/engine/v1/ are compiled with protoc into C++. protobuf and abseil
# are linked statically with hidden visibility so their symbols stay inside the
# module.
#
# Sets ENGINE_WIRE_SOURCES and ENGINE_WIRE_INCLUDE_DIRS in the parent scope; the
# consumer must depend on the engine_wire_proto target and link libprotobuf.
# When TRTLLM_ENABLE_ENGINE_GRPC is ON, also defines trtllm_engine_grpc and sets
# DIRECT_GRPC_SOURCES in the parent scope.

option(TRTLLM_ENABLE_ENGINE_GRPC
       "Enable building static insecure gRPC (trtllm_engine_grpc target)" ON)

function(engine_wire_fetch_protobuf)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_C_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
  set(ABSL_PROPAGATE_CXX_STD ON)
  set(ABSL_ENABLE_INSTALL OFF)
  set(ABSL_BUILD_TESTING OFF)
  set(protobuf_BUILD_TESTS OFF)
  set(protobuf_INSTALL OFF)
  set(protobuf_BUILD_SHARED_LIBS OFF)
  set(protobuf_WITH_ZLIB OFF)
  set(protobuf_ABSL_PROVIDER module)
  FetchContent_MakeAvailable(abseil-cpp protobuf)
endfunction()

if(NOT TARGET libprotobuf)
  engine_wire_fetch_protobuf()
endif()

# Static insecure gRPC (grpc++_unsecure) using TRT-LLM's abseil and protobuf.
# Standalone c-ares and zlib are passed via CARES_ROOT_DIR and ZLIB_ROOT_DIR.
# Only targets linked by consumers are built (EXCLUDE_FROM_ALL).
function(engine_service_fetch_grpc)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(CMAKE_C_VISIBILITY_PRESET hidden)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
  # CMP0077 lets c-ares (max policy 3.10) honor normal variables in option().
  # CMP0126 keeps gRPC's set(CACHE) calls from overriding normal variables here.
  set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
  set(CMAKE_POLICY_DEFAULT_CMP0126 NEW)
  set(BUILD_SHARED_LIBS OFF)
  set(gRPC_BUILD_TESTS OFF)
  set(gRPC_BUILD_CODEGEN OFF)
  set(gRPC_INSTALL OFF)
  set(gRPC_DOWNLOAD_ARCHIVES OFF)
  set(gRPC_USE_SYSTEMD OFF)
  set(gRPC_BUILD_GRPCPP_OTEL_PLUGIN OFF)
  # abseil targets already exist and are reused automatically by gRPC. Pass
  # libprotobuf directly so gRPC does not add a second protobuf build.
  set(gRPC_PROTOBUF_PROVIDER none)
  set(_gRPC_PROTOBUF_LIBRARIES libprotobuf)
  set(gRPC_SSL_PROVIDER none)
  set(gRPC_RE2_PROVIDER none)
  set(gRPC_CARES_PROVIDER module)
  set(CARES_BUILD_TOOLS OFF)
  set(CARES_INSTALL OFF)
  set(CARES_STATIC_PIC ON)
  set(gRPC_ZLIB_PROVIDER module)
  set(ZLIB_BUILD_TESTING OFF)
  set(ZLIB_BUILD_SHARED OFF)
  set(ZLIB_INSTALL OFF)
  FetchContent_MakeAvailable(c-ares zlib grpc)
  set(CARES_ROOT_DIR "${c-ares_SOURCE_DIR}")
  set(ZLIB_ROOT_DIR "${zlib_SOURCE_DIR}")
  add_subdirectory(${grpc_SOURCE_DIR} ${grpc_BINARY_DIR} EXCLUDE_FROM_ALL)
endfunction()

if(TRTLLM_ENABLE_ENGINE_GRPC)
  if(NOT TARGET grpc++_unsecure)
    engine_service_fetch_grpc()
  endif()
  if(NOT TARGET trtllm_engine_grpc)
    # Leaf-consumer-only INTERFACE target: its LINKER:--exclude-libs,ALL option
    # hides all static archive symbols inside the final Python extension module
    # (such as bindings.so or standalone test modules). Never link this target
    # into shared C++ runtime libraries such as libtensorrt_llm.so.
    add_library(trtllm_engine_grpc INTERFACE)
    target_link_libraries(trtllm_engine_grpc INTERFACE grpc++_unsecure)
    if(UNIX AND NOT APPLE)
      # Keep archive symbols hidden inside the consumer shared module. c-ares
      # exports default-visibility symbols that would otherwise leak.
      target_link_options(trtllm_engine_grpc INTERFACE
                          "LINKER:--exclude-libs,ALL")
    endif()
  endif()
endif()

get_filename_component(ENGINE_WIRE_PROTO_ROOT
                       ${CMAKE_CURRENT_SOURCE_DIR}/../../../contracts ABSOLUTE)
set(ENGINE_WIRE_PROTO_NAMES
    capabilities
    common
    control
    disagg
    output
    request
    session
    stats)
set(ENGINE_WIRE_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(ENGINE_WIRE_PY_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated_py)
set(ENGINE_WIRE_PROTO_FILES)
set(ENGINE_WIRE_PB_SOURCES)
set(ENGINE_WIRE_PB_OUTPUTS)
set(ENGINE_WIRE_PY_OUTPUTS ${ENGINE_WIRE_PY_GENERATED_DIR}/__init__.py
                           ${ENGINE_WIRE_PY_GENERATED_DIR}/.contracts-generated)
foreach(name ${ENGINE_WIRE_PROTO_NAMES})
  list(APPEND ENGINE_WIRE_PROTO_FILES
       ${ENGINE_WIRE_PROTO_ROOT}/engine/v1/${name}.proto)
  set(stem ${ENGINE_WIRE_GENERATED_DIR}/engine/v1/${name})
  list(APPEND ENGINE_WIRE_PB_SOURCES ${stem}.pb.cc)
  list(APPEND ENGINE_WIRE_PB_OUTPUTS ${stem}.pb.cc ${stem}.pb.h)
  list(APPEND ENGINE_WIRE_PY_OUTPUTS
       ${ENGINE_WIRE_PY_GENERATED_DIR}/${name}_pb2.py
       ${ENGINE_WIRE_PY_GENERATED_DIR}/${name}_pb2.pyi)
endforeach()

add_custom_command(
  OUTPUT ${ENGINE_WIRE_PB_OUTPUTS}
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${ENGINE_WIRE_GENERATED_DIR}"
  COMMAND $<TARGET_FILE:protobuf::protoc> -I "${ENGINE_WIRE_PROTO_ROOT}"
          "--cpp_out=${ENGINE_WIRE_GENERATED_DIR}" ${ENGINE_WIRE_PROTO_FILES}
  DEPENDS ${ENGINE_WIRE_PROTO_FILES} protobuf::protoc
  COMMENT "Generating C++ for trtllm.engine.v1"
  VERBATIM)

if(NOT Python3_EXECUTABLE)
  find_package(
    Python3
    COMPONENTS Interpreter
    REQUIRED)
endif()
get_filename_component(
  ENGINE_WIRE_PROTO_GENERATOR
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/generate_contract_protos.py
  ABSOLUTE)
add_custom_command(
  OUTPUT ${ENGINE_WIRE_PY_OUTPUTS}
  COMMAND
    "${Python3_EXECUTABLE}" "${ENGINE_WIRE_PROTO_GENERATOR}" --proto-root
    "${ENGINE_WIRE_PROTO_ROOT}" --out-dir "${ENGINE_WIRE_PY_GENERATED_DIR}"
    --protoc $<TARGET_FILE:protobuf::protoc>
  DEPENDS ${ENGINE_WIRE_PROTO_FILES} "${ENGINE_WIRE_PROTO_GENERATOR}"
          protobuf::protoc
  COMMENT "Generating Python bindings for trtllm.engine.v1"
  VERBATIM)

# The outputs of a custom command get a build rule only in this directory, so
# other directories depend on this target instead of on the files.
add_custom_target(engine_wire_proto DEPENDS ${ENGINE_WIRE_PB_OUTPUTS}
                                            ${ENGINE_WIRE_PY_OUTPUTS})

set(ENGINE_WIRE_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/engineWire.cpp ${ENGINE_WIRE_PB_SOURCES}
    PARENT_SCOPE)
set(ENGINE_WIRE_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR} ${ENGINE_WIRE_GENERATED_DIR}
    PARENT_SCOPE)
if(TRTLLM_ENABLE_ENGINE_GRPC)
  set(DIRECT_GRPC_SOURCES
      ${CMAKE_CURRENT_SOURCE_DIR}/direct_grpc/protocolValidator.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/direct_grpc/frameCoalescer.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/direct_grpc/disaggWire.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/direct_grpc/blobStream.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/direct_grpc/controlDispatch.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/direct_grpc/grpcServer.cpp
      PARENT_SCOPE)
else()
  set(DIRECT_GRPC_SOURCES
      ""
      PARENT_SCOPE)
endif()
