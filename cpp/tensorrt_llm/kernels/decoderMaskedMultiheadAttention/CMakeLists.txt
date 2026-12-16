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

if(NOT WIN32)
  target_sources(decoder_attention_src PRIVATE ${SRC_CPP})

  # Split some sources to shared library for Linux
  add_library(${DECODER_SHARED_TARGET_0} SHARED ${SRC_CU})
  set_property(TARGET ${DECODER_SHARED_TARGET_0}
               PROPERTY POSITION_INDEPENDENT_CODE ON)
  set_property(TARGET ${DECODER_SHARED_TARGET_0}
               PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  add_library(${DECODER_SHARED_TARGET_1} SHARED ${SRC_CU_EXTRA})
  set_property(TARGET ${DECODER_SHARED_TARGET_1}
               PROPERTY POSITION_INDEPENDENT_CODE ON)
  set_property(TARGET ${DECODER_SHARED_TARGET_1}
               PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  foreach(target ${DECODER_SHARED_TARGET_0} ${DECODER_SHARED_TARGET_1})
    target_link_libraries(${target} PUBLIC tllm::common_environment)
    include(tllm_cuda_elf)
    tllm_configure_cuda_elf(${target})
  endforeach()
  # Export cascade workspace helpers even without MMHA references.
  target_link_libraries(
    ${DECODER_SHARED_TARGET_0}
    PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,tllm::kernel_cascade_attention>)
else()
  target_sources(decoder_attention_src PRIVATE ${SRC_CPP})
  add_library(tllm_kernel_mmha_instantiations STATIC ${SRC_CU} ${SRC_CU_EXTRA})
  add_library(tllm::kernel_mmha_instantiations ALIAS
              tllm_kernel_mmha_instantiations)
  target_link_libraries(
    tllm_kernel_mmha_instantiations PUBLIC tllm::common_environment
                                           tllm::kernel_cascade_attention)
  set_target_properties(
    tllm_kernel_mmha_instantiations PROPERTIES POSITION_INDEPENDENT_CODE ON
                                               CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_link_libraries(decoder_attention_src
                        PUBLIC tllm::kernel_mmha_instantiations)
endif()

target_link_libraries(decoder_attention_src PUBLIC nvrtc_wrapper_src
                                                   trtllm_gen_fmha_interface)
set_property(TARGET decoder_attention_src PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET decoder_attention_src PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS
                                                   ON)
