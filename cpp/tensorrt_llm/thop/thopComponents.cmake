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

function(tllm_extend_th_common_family target)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" ""
                        "LINK_LIBRARIES;OBJECT_LIBRARIES")
  if(ARG_UNPARSED_ARGUMENTS OR ARG_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR "${target}: invalid family dependency arguments")
  endif()
  target_link_libraries(${target} PRIVATE ${ARG_LINK_LIBRARIES}
                                          ${ARG_OBJECT_LIBRARIES})
  foreach(backend IN LISTS ARG_OBJECT_LIBRARIES)
    target_sources(${target} INTERFACE $<TARGET_OBJECTS:${backend}>)
  endforeach()
endfunction()

function(add_th_common_family target)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" ""
                        "SOURCES;LINK_LIBRARIES;OBJECT_LIBRARIES")
  if(ARG_UNPARSED_ARGUMENTS
     OR ARG_KEYWORDS_MISSING_VALUES
     OR NOT ARG_SOURCES)
    message(FATAL_ERROR "${target}: specify SOURCES and valid family arguments")
  endif()
  add_library(${target} OBJECT ${ARG_SOURCES})
  set_property(GLOBAL APPEND PROPERTY TLLM_TORCH_FAMILIES ${target})
  set_property(TARGET ${target} PROPERTY POSITION_INDEPENDENT_CODE ON)
  set_target_properties(${target} PROPERTIES CXX_STANDARD 20
                                             CXX_STANDARD_REQUIRED ON)
  target_link_libraries(${target} PRIVATE tllm::torch_utils
                                          ${ARG_LINK_LIBRARIES})
  if(ARG_OBJECT_LIBRARIES)
    tllm_extend_th_common_family(${target} OBJECT_LIBRARIES
                                 ${ARG_OBJECT_LIBRARIES})
  endif()
endfunction()

function(tllm_link_th_common_families target)
  # Object backends are already packaged by the facade. Share the families' link
  # dependencies without embedding those backend objects a second time.
  get_property(torch_families GLOBAL PROPERTY TLLM_TORCH_FAMILIES)
  set(family_libraries)
  foreach(family IN LISTS torch_families)
    get_target_property(dependencies ${family} LINK_LIBRARIES)
    foreach(dependency IN LISTS dependencies)
      if(TARGET ${dependency})
        get_target_property(kind ${dependency} TYPE)
        if(kind STREQUAL "OBJECT_LIBRARY")
          continue()
        endif()
      endif()
      list(APPEND family_libraries ${dependency})
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES family_libraries)
  target_link_libraries(${target} PRIVATE ${family_libraries})

endfunction()
