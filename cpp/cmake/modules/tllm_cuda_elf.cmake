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

include_guard(GLOBAL)

function(tllm_configure_cuda_elf target)
  if(WIN32 OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    return()
  endif()
  get_target_property(kind "${target}" TYPE)
  if(NOT kind MATCHES "^(SHARED_LIBRARY|MODULE_LIBRARY|EXECUTABLE)$")
    message(FATAL_ERROR "${target}: CUDA ELF layout requires a final binary")
  endif()
  get_target_property(applied "${target}" TLLM_CUDA_ELF_LAYOUT)
  if(applied)
    return()
  endif()
  set(gold_error
      "GNU gold cannot parse INSERT AFTER in cuda_fatbin.ld. Use GNU ld (BFD) or LLVM lld."
  )
  set(mold_error
      "mold cannot use cuda_fatbin.ld as a section layout script. Use GNU ld (BFD) or LLVM lld."
  )
  get_target_property(target_linker_type "${target}" LINKER_TYPE)
  foreach(linker_type "${CMAKE_LINKER_TYPE}" "${target_linker_type}")
    if(linker_type STREQUAL "GOLD")
      message(FATAL_ERROR "${target}: ${gold_error}")
    elseif(linker_type STREQUAL "MOLD")
      message(FATAL_ERROR "${target}: ${mold_error}")
    elseif(linker_type AND NOT linker_type MATCHES "^(SYSTEM|BFD|LLD)$")
      message(
        WARNING
          "${target}: CUDA ELF layout is tested with GNU ld (BFD) and LLVM lld. Linker type ${linker_type} is untested."
      )
    endif()
  endforeach()
  execute_process(
    COMMAND "${CMAKE_LINKER}" --version
    OUTPUT_VARIABLE linker_version
    ERROR_VARIABLE linker_error
    RESULT_VARIABLE linker_result)
  if(linker_version MATCHES "^GNU gold[ (]")
    message(FATAL_ERROR "${target}: ${gold_error}")
  elseif(linker_version MATCHES "^mold ")
    message(FATAL_ERROR "${target}: ${mold_error}")
  elseif(NOT linker_result EQUAL 0 OR NOT linker_version MATCHES
                                      "(GNU ld[ (]|LLD )")
    message(
      WARNING
        "${target}: CUDA ELF layout is tested with GNU ld (BFD) and LLVM lld. The configured linker is untested: ${linker_version}${linker_error}"
    )
  endif()

  set(script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../templates/cuda_fatbin.ld")
  # Device linking produces another object; only the final host ELF needs this
  # layout.
  target_link_options("${target}" PRIVATE "$<HOST_LINK:LINKER:-T,${script}>")
  set_property(
    TARGET "${target}"
    APPEND
    PROPERTY LINK_DEPENDS "${script}")
  set_property(TARGET "${target}" PROPERTY TLLM_CUDA_ELF_LAYOUT "${script}")
endfunction()
