#
# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION &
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
#

file(GLOB_RECURSE SRC_CPP *.cpp)
# Initialize empty list of src cuda files.
set(SRC_CU)
set(SRC_CU_EXTRA)

# Exclude files in nvrtcWrapper folder; add it as a subdirectory instead.
#
# nvrtcWrapper directory will produce nvrtc_wrapper_src, which is linked to
# decoder_attention_src.
list(FILTER SRC_CPP EXCLUDE REGEX ".*nvrtcWrapper/.*")
add_subdirectory(decoderXQAImplJIT/nvrtcWrapper)

add_library(decoder_attention_src OBJECT)
filter_source_cuda_architectures(
  SOURCE_LIST SRC_CPP
  ARCHS 80 86 89 90 120
  IMPLICIT_FAMILY)

set(basic_heads 32 64 128)
foreach(HEAD ${basic_heads})
  file(GLOB_RECURSE HEAD_SRCS
       instantiation/decoderMaskedMultiheadAttention${HEAD}*.cu)
  list(APPEND SRC_CU ${HEAD_SRCS})
endforeach()

# skip mmha 48, 80, 96, 104, 112, 144, 160, 192 and 224 for fast build
if(FAST_BUILD)
  set(extra_heads 256)
else()
  set(extra_heads
      48
      80
      96
      104
      112
      144
      160
      192
      224
      256)
endif()

foreach(HEAD ${extra_heads})
  file(GLOB_RECURSE HEAD_SRCS
       instantiation/decoderMaskedMultiheadAttention${HEAD}*.cu)
  list(APPEND SRC_CU_EXTRA ${HEAD_SRCS})
endforeach()

target_sources(decoder_attention_src PRIVATE ${SRC_CPP})
include(tllm_cuda_elf)
set_property(GLOBAL PROPERTY TLLM_MMHA_BACKEND_TARGETS "")

function(_tllm_add_mmha_shard target)
  add_library(${target} SHARED ${ARGN})
  set_target_properties(
    ${target}
    PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_link_libraries(${target} PRIVATE tllm::common_environment)
  tllm_configure_cuda_elf(${target})
  set_property(GLOBAL APPEND PROPERTY TLLM_MMHA_BACKEND_TARGETS ${target})
endfunction()

if(NOT WIN32)
  _tllm_add_mmha_shard(decoder_attention_0 ${SRC_CU})
  _tllm_add_mmha_shard(decoder_attention_1 ${SRC_CU_EXTRA})
  # The workspace API is exported even when the shard has no direct cascade
  # calls.
  target_link_libraries(
    decoder_attention_0
    PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm::kernel_cascade_attention>)
  get_property(backends GLOBAL PROPERTY TLLM_MMHA_BACKEND_TARGETS)
  set(artifacts)
  foreach(backend IN LISTS backends)
    string(APPEND artifacts "$<TARGET_FILE:${backend}>\n")
  endforeach()
  file(
    GENERATE
    OUTPUT "${CMAKE_BINARY_DIR}/tllm_decoder_libraries-$<CONFIG>.txt"
    CONTENT "${artifacts}")
else()
  add_library(tllm_kernel_mmha_instantiations STATIC ${SRC_CU} ${SRC_CU_EXTRA})
  add_library(tllm::kernel_mmha_instantiations ALIAS
              tllm_kernel_mmha_instantiations)
  target_link_libraries(
    tllm_kernel_mmha_instantiations PRIVATE tllm::common_environment
                                            tllm::kernel_cascade_attention)
  set_target_properties(
    tllm_kernel_mmha_instantiations
    PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  set_property(GLOBAL PROPERTY TLLM_MMHA_BACKEND_TARGETS
                               tllm_kernel_mmha_instantiations)
  target_link_libraries(decoder_attention_src
                        PUBLIC tllm::kernel_mmha_instantiations)
endif()

target_link_libraries(
  decoder_attention_src
  PUBLIC nvrtc_wrapper_src trtllm_gen_fmha_interface
  PRIVATE tllm::common_environment)
set_target_properties(
  decoder_attention_src PROPERTIES POSITION_INDEPENDENT_CODE ON
                                   CUDA_RESOLVE_DEVICE_SYMBOLS ON)

# The launcher and cascade inherit the kernel component scope's CUDA policy.
# Shards retain their decoder directory policy.
function(tllm_add_attention_decode_component)
  add_tllm_kernel_library(
    tllm_kernel_cascade_attention SOURCES
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cascadeAttentionKernel.cu"
    LINK_LIBRARIES tllm::common_environment)
  set_property(TARGET tllm_kernel_cascade_attention
               PROPERTY CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")

  get_property(backends GLOBAL PROPERTY TLLM_MMHA_BACKEND_TARGETS)
  if(WIN32)
    list(APPEND TLLM_KERNEL_COMPONENT_TARGETS ${backends})
  else()
    # Linux shard 0 retains and exports the cascade workspace API.
    list(REMOVE_ITEM TLLM_KERNEL_COMPONENT_TARGETS
         tllm_kernel_cascade_attention)
  endif()
  add_tllm_kernel_library(
    tllm_kernel_mmha SOURCES
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../decoderMaskedMultiheadAttention.cu"
    LINK_LIBRARIES ${backends})
  add_library(tllm::kernel_attention_decode ALIAS tllm_kernel_mmha)
  set(TLLM_KERNEL_COMPONENT_TARGETS
      "${TLLM_KERNEL_COMPONENT_TARGETS}"
      PARENT_SCOPE)
endfunction()
