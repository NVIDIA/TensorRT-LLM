# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION &
# AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0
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
set(TARGET_NAME tensorrt_llm)
set(SHARED_TARGET ${TARGET_NAME})
set(SHARED_TARGET
    ${SHARED_TARGET}
    PARENT_SCOPE)
set(API_INCLUDE_DIR ${PROJECT_SOURCE_DIR}/include)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/cutlass_extensions/include
                    ${API_INCLUDE_DIR})

get_filename_component(TRTLLM_REPO_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.."
                       ABSOLUTE)
set(TRTLLM_FMHA_PARAMS_GENERATOR
    "${TRTLLM_REPO_ROOT_DIR}/scripts/generate_fmha_params.py")
set(TRTLLM_FMHA_PARAMS_SCHEMAS
    "${TRTLLM_REPO_ROOT_DIR}/tensorrt_llm/_torch/attention/backends/fmha/phased.py"
    "${TRTLLM_REPO_ROOT_DIR}/tensorrt_llm/_torch/attention/backends/interface.py"
    "${TRTLLM_REPO_ROOT_DIR}/tensorrt_llm/_torch/attention/backends/trtllm.py"
    "${TRTLLM_REPO_ROOT_DIR}/tensorrt_llm/_torch/attention/backends/sparse/params.py"
)
# The C++ consumer decides which members of the mirrored runtime classes
# (TrtllmAttention, TrtllmAttentionMetadata) are emitted: a member crosses when
# these sources read it as attn.<name> / meta.<name>.
set(TRTLLM_FMHA_PARAMS_USAGE_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/thop/attentionOp.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/thop/attentionFeature.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/thop/attentionVariant.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/thop/attentionOp.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/thop/phasedFmha.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/thop/phasedFmha.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/nanobind/thop/bindings.cpp")
set(TRTLLM_FMHA_PARAMS_SCHEMA_ARGS "")
foreach(_schema ${TRTLLM_FMHA_PARAMS_SCHEMAS})
  list(APPEND TRTLLM_FMHA_PARAMS_SCHEMA_ARGS --module-path "${_schema}")
endforeach()
foreach(_usage ${TRTLLM_FMHA_PARAMS_USAGE_SOURCES})
  list(APPEND TRTLLM_FMHA_PARAMS_SCHEMA_ARGS --usage-source "${_usage}")
endforeach()
set(TRTLLM_FMHA_PARAMS_GENERATED_INCLUDE_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
# Generate during configuration so clangd can resolve the headers before a
# build.
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS ${TRTLLM_FMHA_PARAMS_GENERATOR}
           ${TRTLLM_FMHA_PARAMS_SCHEMAS} ${TRTLLM_FMHA_PARAMS_USAGE_SOURCES})
execute_process(
  COMMAND
    "${Python3_EXECUTABLE}" "${TRTLLM_FMHA_PARAMS_GENERATOR}"
    ${TRTLLM_FMHA_PARAMS_SCHEMA_ARGS} --class-name FmhaParams --out-dir
    "${TRTLLM_FMHA_PARAMS_GENERATED_INCLUDE_DIR}/tensorrt_llm/thop"
  RESULT_VARIABLE TRTLLM_FMHA_PARAMS_RESULT
  OUTPUT_VARIABLE TRTLLM_FMHA_PARAMS_OUTPUT
  ERROR_VARIABLE TRTLLM_FMHA_PARAMS_OUTPUT)
if(NOT TRTLLM_FMHA_PARAMS_RESULT EQUAL 0)
  message(
    FATAL_ERROR
      "Generating native FmhaParams failed:\n${TRTLLM_FMHA_PARAMS_OUTPUT}")
endif()

set(TARGET_ARCH "unknown")

message(STATUS "CMAKE_SYSTEM_PROCESSOR: ${CMAKE_SYSTEM_PROCESSOR}")
if(NOT WIN32) # Linux
  execute_process(
    COMMAND grep -oP "(?<=^ID=).+" /etc/os-release
    COMMAND tr -d "\""
    COMMAND tr -d "\n"
    RESULT_VARIABLE _OS_ID_SUCCESS
    OUTPUT_VARIABLE OS_ID)
  execute_process(
    COMMAND grep -oP "(?<=^VERSION_ID=).+" /etc/os-release
    COMMAND tr -d "\""
    COMMAND tr -d "\n"
    RESULT_VARIABLE _OS_VERSION_ID_SUCCESS
    OUTPUT_VARIABLE OS_VERSION_ID)
  message(STATUS "Operating System: ${OS_ID}, ${OS_VERSION_ID}")

  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
    set(TARGET_ARCH "x86_64-linux-gnu")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(TARGET_ARCH "aarch64-linux-gnu")
    if(NOT ${OS_ID} MATCHES "ubuntu" OR ${OS_VERSION_ID} VERSION_LESS 22.04)
      message(
        FATAL_ERROR
          "The minimum system requirement for aarch64 is Ubuntu 22.04.")
    endif()
  else()
    message(
      FATAL_ERROR
        "The system processor type is unsupported: ${CMAKE_SYSTEM_PROCESSOR}")
  endif()
else() # Windows
  # AMD64, IA64, ARM64, EM64T, X86
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64")
    set(TARGET_ARCH "x86_64-windows-msvc")
  else()
    message(
      FATAL_ERROR
        "The system processor type is unsupported: ${CMAKE_SYSTEM_PROCESSOR}")
  endif()
endif()

if(ENABLE_MULTI_DEVICE)
  find_package(MPI REQUIRED)
  message(STATUS "Using MPI_C_INCLUDE_DIRS: ${MPI_C_INCLUDE_DIRS}")
  message(STATUS "Using MPI_C_LIBRARIES: ${MPI_C_LIBRARIES}")
  include_directories(${MPI_C_INCLUDE_DIRS})
endif()

if(ENABLE_NVSHMEM)
  # Add hints for aarch64
  find_package(NVSHMEM REQUIRED HINTS /usr/lib/sbsa-linux-gnu/cmake/nvshmem/)
  include_directories(/usr/include/nvshmem/)
endif()

if(NOT WIN32)
  set(DECODER_SHARED_TARGET_0 decoder_attention_0)
  set(DECODER_SHARED_TARGET_1 decoder_attention_1)
endif()

# Build internal cutlass kernels as subproject
if(INTERNAL_CUTLASS_KERNELS_PATH)
  set(BUILD_INTERNAL_CUTLASS_KERNELS ON)
  set(BUILD_NVRTC_WRAPPER ON)
  if(NOT EXISTS ${INTERNAL_CUTLASS_KERNELS_PATH}/CMakeLists.txt
     AND EXISTS ${INTERNAL_CUTLASS_KERNELS_PATH}/cpp/CMakeLists.txt)
    set(INTERNAL_CUTLASS_KERNELS_PATH ${INTERNAL_CUTLASS_KERNELS_PATH}/cpp)
  endif()

  add_subdirectory(${INTERNAL_CUTLASS_KERNELS_PATH}
                   ${PROJECT_BINARY_DIR}/internal_cutlass_kernels)
endif()

# Import internal cutlass kernels
set(INTERNAL_CUTLASS_KERNELS_TARGET
    tensorrt_llm_internal_cutlass_kernels_static)
set(INTERNAL_CUTLASS_KERNELS_TARGET_ARCH ${TARGET_ARCH})
if(NOT INTERNAL_CUTLASS_KERNELS_PATH)
  add_library(${INTERNAL_CUTLASS_KERNELS_TARGET} STATIC IMPORTED)
  set(INTERNAL_CUTLASS_KERNELS_LIB_TARBALL
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/internal_cutlass_kernels/${INTERNAL_CUTLASS_KERNELS_TARGET_ARCH}/${INTERNAL_CUTLASS_KERNELS_TARGET}.tar.xz"
  )
  if(NOT WIN32) # Linux
    set(INTERNAL_CUTLASS_KERNELS_LIB_NAME
        "lib${INTERNAL_CUTLASS_KERNELS_TARGET}.a")
  else() # Windows
    set(INTERNAL_CUTLASS_KERNELS_LIB_NAME
        "${INTERNAL_CUTLASS_KERNELS_TARGET}.lib")
  endif()
  set(INTERNAL_CUTLASS_KERNELS_LIB_PATH
      "${CMAKE_CURRENT_BINARY_DIR}/${INTERNAL_CUTLASS_KERNELS_LIB_NAME}")
  add_custom_command(
    OUTPUT ${INTERNAL_CUTLASS_KERNELS_LIB_PATH}
    COMMAND ${CMAKE_COMMAND} -E tar xf ${INTERNAL_CUTLASS_KERNELS_LIB_TARBALL}
    DEPENDS ${INTERNAL_CUTLASS_KERNELS_LIB_TARBALL}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    VERBATIM)
  add_custom_target(${INTERNAL_CUTLASS_KERNELS_TARGET}_helper
                    DEPENDS ${INTERNAL_CUTLASS_KERNELS_LIB_PATH})
  add_dependencies(${INTERNAL_CUTLASS_KERNELS_TARGET}
                   ${INTERNAL_CUTLASS_KERNELS_TARGET}_helper)
  set_property(TARGET ${INTERNAL_CUTLASS_KERNELS_TARGET}
               PROPERTY IMPORTED_LOCATION ${INTERNAL_CUTLASS_KERNELS_LIB_PATH})
  target_include_directories(
    ${INTERNAL_CUTLASS_KERNELS_TARGET}
    INTERFACE
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/internal_cutlass_kernels/include")
  file(SIZE ${INTERNAL_CUTLASS_KERNELS_LIB_TARBALL}
       INTERNAL_CUTLASS_KERNELS_LIB_SIZE)
  if(INTERNAL_CUTLASS_KERNELS_LIB_SIZE LESS 1024)
    message(
      FATAL_ERROR
        "The internal_cutlass_kernels library is truncated or incomplete. This is usually caused by using Git LFS (Large File Storage) incorrectly. Please try running command `git lfs install && git lfs pull`."
    )
  endif()
endif()

find_package(Threads REQUIRED)
add_subdirectory(common)

add_subdirectory(kernels)
add_subdirectory(runtime)

add_subdirectory(batch_manager)

set(UCX_WRAPPER_TARGET tensorrt_llm_ucx_wrapper)

if(NIXL_ROOT)
  set(NIXL_WRAPPER_TARGET tensorrt_llm_nixl_wrapper)
  set(TRANSFER_AGENT_BINDING_TARGET tensorrt_llm_transfer_agent_binding)
endif()

if(MOONCAKE_ROOT)
  set(MOONCAKE_WRAPPER_TARGET tensorrt_llm_mooncake_wrapper)
endif()

add_subdirectory(executor)

set(TRTLLM_LINK_LIBS
    ${CUDA_DRV_LIB}
    ${CUBLAS_LIB}
    ${CUBLASLT_LIB}
    ${CURAND_LIB}
    ${CMAKE_DL_LIBS}
    kernels_src
    flash_mla_src
    context_attention_src
    decoder_attention_src
    trtllm_gen_fmha
    trtllm_gen_fp8_block_scale_moe
    trtllm_gen_fp8_block_scale_moe_routing
    trtllm_gen_gemm
    trtllm_gen_gemm_gated_act
    trtllm_gen_batched_gemm
    selective_scan_src
    mamba2_mtp_ssm_cache_src
    kda_decode_src
    kimi_k3_attn_res_src
    ws_layernorm_src
    fusedGatedRMSNormQuant_src
    fpA_intB_gemm_src
    # moe_gemm_src
    fb_gemm_src
    cutlass_src
    cute_dsl_src
    compressorKernels_src
    csa2_sparse_context_src
    csa2_sparse_decode_src
    csa2_indexer_sm103_src
    csa2_sm103_kernels_src
    fusedSamplingKernels_src
    mhcKernels_src
    mhcSm103Kernels_src
    ${DECODER_SHARED_TARGET_0}
    ${DECODER_SHARED_TARGET_1})
if(USING_OSS_CUTLASS_LOW_LATENCY_GEMM)
  set(TRTLLM_LINK_LIBS ${TRTLLM_LINK_LIBS} low_latency_gemm_src)
  message(STATUS "USING_OSS_CUTLASS_LOW_LATENCY_GEMM")
endif()

if(USING_OSS_CUTLASS_FP4_GEMM)
  set(TRTLLM_LINK_LIBS ${TRTLLM_LINK_LIBS} fp4_gemm_src)
  message(STATUS "USING_OSS_CUTLASS_FP4_GEMM")
endif()

if(USING_OSS_CUTLASS_MOE_GEMM)
  set(TRTLLM_LINK_LIBS ${TRTLLM_LINK_LIBS} moe_gemm_src)
  message(STATUS "USING_OSS_CUTLASS_MOE_GEMM")
else()
  set(TRTLLM_LINK_LIBS ${TRTLLM_LINK_LIBS} moe_host_src)
endif()

if(USING_OSS_CUTLASS_ALLREDUCE_GEMM)
  set(TRTLLM_LINK_LIBS ${TRTLLM_LINK_LIBS} ar_gemm_src)
  message(STATUS "USING_OSS_CUTLASS_ALLREDUCE_GEMM")
endif()

if(ENABLE_MULTI_DEVICE)
  set(TRTLLM_LINK_LIBS ${TRTLLM_LINK_LIBS} ${MPI_C_LIBRARIES} ${NCCL_LIB})
endif()

if(ENABLE_NVSHMEM)
  set(TRTLLM_LINK_LIBS ${TRTLLM_LINK_LIBS} nvshmem::nvshmem_host
                       nvshmem::nvshmem_device)
endif()

if(NOT WIN32) # Unix-like compilers
  set(UNDEFINED_FLAG "-Wl,--no-undefined")
  set(AS_NEEDED_FLAG "-Wl,--as-needed")
  set(NO_AS_NEEDED_FLAG "-Wl,--no-as-needed")
else() # Windows
  set(UNDEFINED_FLAG "")
  set(AS_NEEDED_FLAG "")
  set(NO_AS_NEEDED_FLAG "")
endif()

set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

add_library(${SHARED_TARGET} SHARED)

set_target_properties(
  ${SHARED_TARGET}
  PROPERTIES CXX_STANDARD "20" CXX_STANDARD_REQUIRED "YES" CXX_EXTENSIONS "NO"
             LINK_FLAGS "${AS_NEEDED_FLAG} ${UNDEFINED_FLAG}")

include(tllm_cutlass_runtime)
tllm_localize_cutlass_runtime_helpers(${SHARED_TARGET})
include(tllm_cubin_archive)
tllm_configure_cubin_lrodata_layout(${SHARED_TARGET})

# Keep statically linked NVRTC symbols local so they cannot be interposed by a
# dynamic NVRTC loaded elsewhere in the process.
if(NOT WIN32 AND NOT NVRTC_DYNAMIC_LINKING)
  target_link_options(
    ${SHARED_TARGET} PRIVATE
    "LINKER:--exclude-libs,$<TARGET_FILE_NAME:${NVRTC_LIB}>"
    "LINKER:--exclude-libs,$<TARGET_FILE_NAME:${NVRTC_BUILTINS_LIB}>")
endif()

target_link_libraries(${SHARED_TARGET} PUBLIC ${TRTLLM_LINK_LIBS})

find_library(TORCH_PYTHON_LIB torch_python REQUIRED
             HINTS ${TORCH_INSTALL_PREFIX}/lib)
target_link_libraries(
  ${SHARED_TARGET} PRIVATE ${TORCH_PYTHON_LIB} Python3::Python pg_utils
                           tensorrt_llm_xgrammar_static Threads::Threads)

set(TLLM_FACADE_COMPONENT_TARGETS
    ipc_nvls_memory_src
    tllm_batch_cache_transceiver
    tllm_batch_context_progress
    tllm_batch_request_info
    tllm_batch_rnn_cache_routing
    tllm_batch_scheduler
    tllm_common_attention_workspace
    tllm_common_cublas
    tllm_common_cuda
    tllm_common_cuda_architectures
    tllm_common_environment
    tllm_common_error
    tllm_common_fp8
    tllm_common_ip
    tllm_common_logging
    tllm_common_mcast_registry
    tllm_common_native_memory
    tllm_common_nccl
    tllm_common_nccl_comm
    tllm_common_op_utils
    tllm_common_profiler
    tllm_common_safetensors
    tllm_common_sage_quant
    tllm_common_sage_scale_geometry
    tllm_context_transfer_consensus
    tllm_executor_agent_connection
    tllm_executor_agent_name
    tllm_executor_cache_routing
    tllm_executor_cache_transfer_cuda
    tllm_executor_json_serialization
    tllm_executor_kv_cache_events
    tllm_executor_memory_desc
    tllm_executor_mpi_connection
    tllm_executor_serialization
    tllm_executor_socket_serialization
    tllm_executor_transfer_agent
    tllm_executor_types
    tllm_executor_values
    tllm_kernel_kv_cache_copy
    tllm_kv_cache
    tllm_kv_cache_host_memory
    tllm_kv_cache_legacy
    tllm_kv_cache_v2_utils
    tllm_peft_cache
    tllm_runtime_buffers
    tllm_runtime_debug
    tllm_runtime_distributed
    tllm_runtime_gdr
    tllm_runtime_host_accessible_memory
    tllm_runtime_ipc
    tllm_runtime_locality
    tllm_runtime_lora
    tllm_runtime_lora_cache
    tllm_runtime_memory
    tllm_runtime_moe_load_balance
    tllm_runtime_multicast
    tllm_runtime_nccl
    tllm_runtime_numpy
    tllm_runtime_nvls_buffers
    tllm_runtime_topology
    tllm_runtime_utils
    tllm_runtime_worker_pool
    userbuffers_src)

if(BUILD_PYT)
  list(APPEND TLLM_FACADE_COMPONENT_TARGETS tllm_common_profiler_metadata)
endif()

foreach(component ${TLLM_FACADE_COMPONENT_TARGETS} fp8_blockscale_gemm_src
                  ${INTERNAL_CUTLASS_KERNELS_TARGET})
  target_link_libraries(${SHARED_TARGET}
                        PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,${component}>)
endforeach()

foreach(component IN LISTS TLLM_KERNEL_COMPONENT_TARGETS)
  target_link_libraries(${SHARED_TARGET}
                        PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,${component}>)
  set_property(TARGET ${SHARED_TARGET}
               PROPERTY LINK_LIBRARY_OVERRIDE_${component} WHOLE_ARCHIVE)
endforeach()

# Components also link each other normally; retain all component exports here.
foreach(component IN LISTS TLLM_FACADE_COMPONENT_TARGETS)
  set_property(TARGET ${SHARED_TARGET}
               PROPERTY LINK_LIBRARY_OVERRIDE_${component} WHOLE_ARCHIVE)
endforeach()

# Link kernel_src and cutlass_src. static internal cutlass lib overridden.
target_link_libraries(${SHARED_TARGET} PUBLIC kernels_src cutlass_src)

if(TARGET ${UCX_WRAPPER_TARGET})
  add_dependencies(${SHARED_TARGET} ${UCX_WRAPPER_TARGET})
endif()

if(TARGET ${NIXL_WRAPPER_TARGET})
  add_dependencies(${SHARED_TARGET} ${NIXL_WRAPPER_TARGET})
endif()

if(TARGET ${MOONCAKE_WRAPPER_TARGET})
  add_dependencies(${SHARED_TARGET} ${MOONCAKE_WRAPPER_TARGET})
endif()

if(NOT WIN32)
  # Load libraries at $PREFIX/lib from
  # $PREFIX/lib/python3.12/site-packages/tensorrt_llm/libs
  set_target_properties(${SHARED_TARGET}
                        PROPERTIES BUILD_RPATH "$ORIGIN;$ORIGIN/../../../..")
endif()

set(TRTLLM_X86_64_PC32_WINDOW_MAX_PCT
    "85"
    CACHE
      STRING
      "Maximum allowed percentage of the 2 GiB x86_64 R_X86_64_PC32 window for libtensorrt_llm.so (0 disables)."
)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64"
   AND CMAKE_READELF
   AND TRTLLM_X86_64_PC32_WINDOW_MAX_PCT GREATER 0)
  add_custom_command(
    TARGET ${SHARED_TARGET}
    POST_BUILD
    COMMAND
      "${Python3_EXECUTABLE}"
      "${TRTLLM_REPO_ROOT_DIR}/scripts/check_elf_section_layout.py"
      "$<TARGET_FILE:${SHARED_TARGET}>" --readelf "${CMAKE_READELF}"
      --max-window-pct "${TRTLLM_X86_64_PC32_WINDOW_MAX_PCT}"
    COMMENT "Checking x86_64 PC32 section window of libtensorrt_llm.so"
    VERBATIM)
endif()

if(BUILD_PYT)
  add_subdirectory(thop)
  # modeling_v2 family libraries: torch-op libraries loaded on demand.
  add_subdirectory(modeling_v2)
  add_subdirectory(visual_gen)
endif()

add_subdirectory(nanobind)

if(BUILD_DEEP_EP)
  add_subdirectory(deep_ep)
endif()

if(BUILD_PYT AND BUILD_NCCL_EXTENSIONS)
  add_subdirectory(nccl_extensions)
endif()

if(BUILD_DEEP_GEMM)
  add_subdirectory(deep_gemm)
endif()

if(BUILD_FLASH_MLA)
  add_subdirectory(flash_mla)
endif()
