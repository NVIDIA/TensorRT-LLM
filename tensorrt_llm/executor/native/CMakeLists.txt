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

# Native codec of the trtllm.engine.v1 wire and static insecure gRPC build
# support for the rank-0 engine service, compiled into the bindings module. The
# eight contract protos under contracts/engine/v1/ plus
# grpc/health/v1/health.proto are compiled with protoc into C++. protobuf,
# abseil, and gRPC are linked statically with hidden visibility so their symbols
# stay inside the module.
#
# Exports ENGINE_WIRE_SOURCES, ENGINE_WIRE_INCLUDE_DIRS,
# ENGINE_WIRE_LINK_LIBRARIES, and ENGINE_SERVICE_HEALTH_PB_SOURCES to the parent
# scope when included via add_subdirectory(); the consumer must depend on the
# engine_wire_proto target and link ENGINE_WIRE_LINK_LIBRARIES.

option(
  TRTLLM_ENABLE_ENGINE_GRPC
  "Fetch and configure static insecure gRPC (grpc++_unsecure) for native engine service targets"
  ON)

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

# gRPC's C++ library without TLS (grpc++_unsecure). It builds on the abseil and
# protobuf above; its c-ares and zlib are its own (re2 is unused by insecure
# targets). Only what consumers link is built (EXCLUDE_FROM_ALL).
function(engine_service_fetch_grpc)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(CMAKE_C_VISIBILITY_PRESET hidden)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
  # gRPC's set(CACHE) and option() keep the values set here
  set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
  set(CMAKE_POLICY_DEFAULT_CMP0126 NEW)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
  set(BUILD_SHARED_LIBS OFF)
  set(gRPC_BUILD_TESTS OFF)
  set(gRPC_BUILD_CODEGEN OFF)
  set(gRPC_INSTALL OFF)
  set(gRPC_DOWNLOAD_ARCHIVES OFF)
  set(gRPC_USE_SYSTEMD OFF)
  set(gRPC_BUILD_GRPCPP_OTEL_PLUGIN OFF)
  foreach(
    plugin
    CPP
    CSHARP
    NODE
    OBJECTIVE_C
    PHP
    PYTHON
    RUBY)
    set(gRPC_BUILD_GRPC_${plugin}_PLUGIN OFF)
  endforeach()
  # abseil's targets exist already, which gRPC takes as they are; protobuf is
  # libprotobuf, given by hand
  set(gRPC_ABSL_PROVIDER module)
  set(gRPC_PROTOBUF_PROVIDER none)
  FetchContent_GetProperties(protobuf)
  set(_gRPC_PROTOBUF_LIBRARIES libprotobuf)
  set(_gRPC_PROTOBUF_WELLKNOWN_INCLUDE_DIR ${protobuf_SOURCE_DIR}/src)
  set(gRPC_SSL_PROVIDER none)
  set(gRPC_CARES_PROVIDER module)
  set(gRPC_RE2_PROVIDER none)
  set(gRPC_ZLIB_PROVIDER module)
  set(gRPC_BENCHMARK_PROVIDER none)
  FetchContent_MakeAvailable(grpc)
  add_subdirectory(${grpc_SOURCE_DIR} ${grpc_BINARY_DIR} EXCLUDE_FROM_ALL)
endfunction()

set(ENGINE_WIRE_LINK_LIBRARIES libprotobuf)
if(TRTLLM_ENABLE_ENGINE_GRPC)
  if(NOT TARGET grpc++_unsecure)
    engine_service_fetch_grpc()
  endif()
  list(APPEND ENGINE_WIRE_LINK_LIBRARIES grpc++_unsecure)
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

set(ENGINE_SERVICE_HEALTH_PROTO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/proto")
set(ENGINE_SERVICE_HEALTH_PROTO
    "${ENGINE_SERVICE_HEALTH_PROTO_ROOT}/grpc/health/v1/health.proto")
set(ENGINE_SERVICE_HEALTH_PB_CC
    "${ENGINE_WIRE_GENERATED_DIR}/grpc/health/v1/health.pb.cc")
set(ENGINE_SERVICE_HEALTH_PB_H
    "${ENGINE_WIRE_GENERATED_DIR}/grpc/health/v1/health.pb.h")

add_custom_command(
  OUTPUT "${ENGINE_SERVICE_HEALTH_PB_CC}" "${ENGINE_SERVICE_HEALTH_PB_H}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${ENGINE_WIRE_GENERATED_DIR}"
  COMMAND
    $<TARGET_FILE:protobuf::protoc> -I "${ENGINE_SERVICE_HEALTH_PROTO_ROOT}"
    "--cpp_out=${ENGINE_WIRE_GENERATED_DIR}" "${ENGINE_SERVICE_HEALTH_PROTO}"
  DEPENDS "${ENGINE_SERVICE_HEALTH_PROTO}" protobuf::protoc
  COMMENT "Generating C++ for grpc.health.v1"
  VERBATIM)

list(APPEND ENGINE_WIRE_PB_SOURCES "${ENGINE_SERVICE_HEALTH_PB_CC}")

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
# other directories depend on these targets instead of on the files.
add_custom_target(
  engine_service_health_proto DEPENDS "${ENGINE_SERVICE_HEALTH_PB_CC}"
                                      "${ENGINE_SERVICE_HEALTH_PB_H}")
add_custom_target(engine_wire_proto DEPENDS ${ENGINE_WIRE_PB_OUTPUTS}
                                            ${ENGINE_WIRE_PY_OUTPUTS})
add_dependencies(engine_wire_proto engine_service_health_proto)

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(ENGINE_WIRE_SOURCES
      ${CMAKE_CURRENT_SOURCE_DIR}/engineWire.cpp ${ENGINE_WIRE_PB_SOURCES}
      PARENT_SCOPE)
  set(ENGINE_WIRE_INCLUDE_DIRS
      ${CMAKE_CURRENT_SOURCE_DIR} ${ENGINE_WIRE_GENERATED_DIR}
      PARENT_SCOPE)
  set(ENGINE_SERVICE_HEALTH_PB_SOURCES
      "${ENGINE_SERVICE_HEALTH_PB_CC}"
      PARENT_SCOPE)
  set(ENGINE_WIRE_LINK_LIBRARIES
      ${ENGINE_WIRE_LINK_LIBRARIES}
      PARENT_SCOPE)
endif()
