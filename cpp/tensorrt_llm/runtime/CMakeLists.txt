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
include(FetchContent)

include_directories(${API_INCLUDE_DIR}/tensorrt_llm/runtime)

if(NOT WIN32)
  # additional warnings
  #
  # Ignore overloaded-virtual warning. We intentionally change parameters of
  # some methods in derived class.
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
  if(WARNING_IS_ERROR)
    message(STATUS "Treating warnings as errors in GCC compilation")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror")
  endif()
else() # Windows
  # warning level 4
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4")
endif()

set(RUNTIME_MEMORY_SRCS cudaMemPool.cpp memoryCounters.cpp)
set(RUNTIME_BUFFERS_SRCS bufferManager.cpp iBuffer.cpp iTensor.cpp
                         tllmBuffers.cpp virtualMemory.cpp)
set(RUNTIME_DISTRIBUTED_SRCS utils/mpiUtils.cpp worldConfig.cpp)

add_library(tllm_runtime_topology STATIC moeLoadBalancer/topologyDetector.cpp)
add_library(tllm::runtime_topology ALIAS tllm_runtime_topology)
target_link_libraries(tllm_runtime_topology PUBLIC tllm::common_cuda
                                                   Threads::Threads)
if(NOT WIN32)
  target_link_libraries(tllm_runtime_topology PUBLIC NUMA::NUMA)
endif()

add_library(tllm_runtime_memory STATIC ${RUNTIME_MEMORY_SRCS})
add_library(tllm::runtime_memory ALIAS tllm_runtime_memory)
target_link_libraries(
  tllm_runtime_memory
  PUBLIC tllm::common_logging CUDA::cudart
  PRIVATE Threads::Threads)

add_library(tllm_runtime_buffers STATIC ${RUNTIME_BUFFERS_SRCS})
add_library(tllm::runtime_buffers ALIAS tllm_runtime_buffers)
target_link_libraries(
  tllm_runtime_buffers PUBLIC tllm::runtime_memory tllm::common_cuda
                              CUDA::cuda_driver)

add_library(tllm_runtime_distributed STATIC ${RUNTIME_DISTRIBUTED_SRCS})
add_library(tllm::runtime_distributed ALIAS tllm_runtime_distributed)
target_link_libraries(tllm_runtime_distributed
                      PUBLIC tllm::common_logging CUDA::cudart Threads::Threads)
target_compile_definitions(
  tllm_runtime_distributed
  PUBLIC ENABLE_MULTI_DEVICE=$<BOOL:${ENABLE_MULTI_DEVICE}>)
if(ENABLE_MULTI_DEVICE)
  target_link_libraries(tllm_runtime_distributed PUBLIC MPI::MPI_C)
endif()

add_library(ipc_nvls_memory_src STATIC ipcNvlsMemory.cu ipcSocket.cpp
                                       mcastGroupComm.cpp)
add_library(tllm::runtime_ipc_nvls ALIAS ipc_nvls_memory_src)
target_link_libraries(
  ipc_nvls_memory_src PUBLIC tllm::common_cuda tllm::common_native_memory
                             tllm::runtime_distributed CUDA::cuda_driver)
target_compile_features(ipc_nvls_memory_src PUBLIC cxx_std_20)
set_target_properties(
  ipc_nvls_memory_src
  PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
if(ENABLE_MULTI_DEVICE)
  target_link_libraries(ipc_nvls_memory_src PRIVATE ${NCCL_LIB})
endif()
if(ENABLE_NVSHMEM)
  target_link_libraries(ipc_nvls_memory_src PRIVATE nvshmem::nvshmem_host
                                                    nvshmem::nvshmem_device)
endif()

add_library(tllm_runtime_ipc STATIC ipcUtils.cpp)
add_library(tllm::runtime_ipc ALIAS tllm_runtime_ipc)
target_link_libraries(
  tllm_runtime_ipc
  PUBLIC tllm::runtime_buffers tllm::runtime_distributed
  PRIVATE tllm::common_environment)
if(ENABLE_MULTI_DEVICE)
  target_link_libraries(tllm_runtime_ipc PUBLIC tllm::kernel_custom_all_reduce)
endif()
target_compile_features(tllm_runtime_ipc PUBLIC cxx_std_20)
set_target_properties(tllm_runtime_ipc PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(tllm_runtime_worker_pool STATIC workerPool.cpp)
add_library(tllm::runtime_worker_pool ALIAS tllm_runtime_worker_pool)
target_link_libraries(
  tllm_runtime_worker_pool
  PUBLIC tllm::common_headers Threads::Threads
  PRIVATE tllm::common_error tllm::common_logging CUDA::cudart)

add_library(tllm_runtime_numpy STATIC utils/numpyUtils.cpp)
add_library(tllm::runtime_numpy ALIAS tllm_runtime_numpy)
target_link_libraries(tllm_runtime_numpy PUBLIC tllm::runtime_buffers)
target_compile_features(tllm_runtime_numpy PUBLIC cxx_std_20)
set_target_properties(tllm_runtime_numpy PROPERTIES POSITION_INDEPENDENT_CODE
                                                    ON)

add_library(tllm_runtime_gdr STATIC moeLoadBalancer/gdrwrap.cpp)
add_library(tllm::runtime_gdr ALIAS tllm_runtime_gdr)
target_link_libraries(
  tllm_runtime_gdr
  PUBLIC tllm::common_logging CUDA::cudart
  PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
target_compile_features(tllm_runtime_gdr PUBLIC cxx_std_20)
set_target_properties(tllm_runtime_gdr PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(tllm_runtime_host_accessible_memory STATIC
            moeLoadBalancer/hostAccessibleDeviceAllocator.cpp)
add_library(tllm::runtime_host_accessible_memory ALIAS
            tllm_runtime_host_accessible_memory)
target_link_libraries(
  tllm_runtime_host_accessible_memory
  PUBLIC tllm::runtime_gdr tllm::runtime_topology tllm::common_native_memory
         Threads::Threads
  PRIVATE tllm::common_environment)
if(NOT WIN32)
  target_link_libraries(tllm_runtime_host_accessible_memory PUBLIC NUMA::NUMA)
endif()
target_compile_features(tllm_runtime_host_accessible_memory PUBLIC cxx_std_20)
set_target_properties(tllm_runtime_host_accessible_memory
                      PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(tllm_runtime_moe_load_balance STATIC
            moeLoadBalancer/moeLoadBalancer.cpp)
add_library(tllm::runtime_moe_load_balance ALIAS tllm_runtime_moe_load_balance)
target_link_libraries(
  tllm_runtime_moe_load_balance
  PUBLIC tllm::common_cuda Threads::Threads
  PRIVATE tllm::runtime_host_accessible_memory tllm::kernel_moe_load_balance)
target_compile_features(tllm_runtime_moe_load_balance PUBLIC cxx_std_20)
set_target_properties(tllm_runtime_moe_load_balance
                      PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(tllm_runtime_locality STATIC
            locality_domain/locality_domain_utils.cpp)
add_library(tllm::runtime_locality ALIAS tllm_runtime_locality)
target_link_libraries(
  tllm_runtime_locality
  PUBLIC tllm::common_cuda CUDA::cuda_driver
  PRIVATE Threads::Threads)
target_compile_features(tllm_runtime_locality PUBLIC cxx_std_20)
set_target_properties(tllm_runtime_locality PROPERTIES POSITION_INDEPENDENT_CODE
                                                       ON)

add_library(tllm_runtime_lora STATIC loraModule.cpp loraUtils.cpp)
add_library(tllm::runtime_lora ALIAS tllm_runtime_lora)
target_link_libraries(tllm_runtime_lora PUBLIC tllm::runtime_buffers
                                               tllm::runtime_distributed)
target_compile_features(tllm_runtime_lora PUBLIC cxx_std_20)
set_target_properties(tllm_runtime_lora PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(tllm_runtime_lora_cache STATIC loraCache.cpp)
add_library(tllm::runtime_lora_cache ALIAS tllm_runtime_lora_cache)
target_link_libraries(
  tllm_runtime_lora_cache
  PUBLIC tllm::runtime_lora
  PRIVATE Threads::Threads)
target_compile_features(tllm_runtime_lora_cache PUBLIC cxx_std_20)
set_target_properties(tllm_runtime_lora_cache
                      PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(tllm_runtime_utils STATIC utils/runtimeUtils.cpp)
add_library(tllm::runtime_utils ALIAS tllm_runtime_utils)
target_link_libraries(tllm_runtime_utils PUBLIC tllm::runtime_buffers
                                                tllm::runtime_distributed)
target_compile_features(tllm_runtime_utils PUBLIC cxx_std_20)
set_target_properties(tllm_runtime_utils PROPERTIES POSITION_INDEPENDENT_CODE
                                                    ON)

foreach(component
        tllm_runtime_memory tllm_runtime_buffers tllm_runtime_distributed
        tllm_runtime_topology tllm_runtime_worker_pool)
  target_compile_features(${component} PUBLIC cxx_std_20)
  set_target_properties(${component} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endforeach()

add_library(tllm_runtime_debug STATIC utils/debugUtils.cu)
add_library(tllm::runtime_debug ALIAS tllm_runtime_debug)
target_link_libraries(tllm_runtime_debug PUBLIC tllm::runtime_buffers)
target_compile_features(tllm_runtime_debug PUBLIC cxx_std_20)
set_target_properties(
  tllm_runtime_debug
  PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
add_cuda_architectures(tllm_runtime_debug 89)

add_library(tllm_runtime_nvls_buffers STATIC bufferManagerNvls.cpp)
add_library(tllm::runtime_nvls_buffers ALIAS tllm_runtime_nvls_buffers)
target_link_libraries(
  tllm_runtime_nvls_buffers
  PUBLIC tllm::runtime_buffers
  PRIVATE tllm::runtime_ipc_nvls)
target_compile_features(tllm_runtime_nvls_buffers PUBLIC cxx_std_20)
set_target_properties(
  tllm_runtime_nvls_buffers PROPERTIES CXX_EXTENSIONS OFF
                                       POSITION_INDEPENDENT_CODE ON)

add_library(tllm_runtime_multicast STATIC mcastDeviceMemory.cpp)
add_library(tllm::runtime_multicast ALIAS tllm_runtime_multicast)
target_link_libraries(tllm_runtime_multicast PUBLIC tllm::runtime_ipc_nvls
                                                    tllm::common_mcast_registry)
target_compile_features(tllm_runtime_multicast PUBLIC cxx_std_20)
set_target_properties(
  tllm_runtime_multicast PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE
                                                       ON)

add_library(tllm_runtime_nccl STATIC ncclCommunicator.cpp)
add_library(tllm::runtime_nccl ALIAS tllm_runtime_nccl)
target_link_libraries(
  tllm_runtime_nccl
  PUBLIC tllm::runtime_distributed
  PRIVATE tllm::common_environment Threads::Threads)
if(ENABLE_MULTI_DEVICE)
  target_link_libraries(tllm_runtime_nccl PRIVATE tllm::runtime_ipc_nvls
                                                  ${NCCL_LIB})
  target_include_directories(tllm_runtime_nccl SYSTEM
                             PRIVATE ${NCCL_INCLUDE_DIR})
endif()
target_compile_features(tllm_runtime_nccl PUBLIC cxx_std_20)
set_target_properties(tllm_runtime_nccl PROPERTIES CXX_EXTENSIONS OFF
                                                   POSITION_INDEPENDENT_CODE ON)

# Add utils subdirectory for pg_utils module
add_subdirectory(utils)
