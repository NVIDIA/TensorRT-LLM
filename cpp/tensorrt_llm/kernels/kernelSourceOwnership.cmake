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

function(_tllm_collect_kernel_build out_targets out_directories directory)
  get_property(
    targets
    DIRECTORY "${directory}"
    PROPERTY BUILDSYSTEM_TARGETS)
  get_property(
    children
    DIRECTORY "${directory}"
    PROPERTY SUBDIRECTORIES)
  set(directories "${directory}")
  foreach(child IN LISTS children)
    _tllm_collect_kernel_build(child_targets child_directories "${child}")
    list(APPEND targets ${child_targets})
    list(APPEND directories ${child_directories})
  endforeach()
  set(${out_targets}
      ${targets}
      PARENT_SCOPE)
  set(${out_directories}
      ${directories}
      PARENT_SCOPE)
endfunction()

function(tllm_check_kernel_source_ownership)
  cmake_parse_arguments(PARSE_ARGV 0 ARG "" ""
                        "TARGETS;DELEGATED_DIRECTORIES;DISABLED_SOURCES")
  if(ARG_UNPARSED_ARGUMENTS
     OR ARG_KEYWORDS_MISSING_VALUES
     OR NOT ARG_TARGETS)
    message(FATAL_ERROR "Kernel ownership audit requires explicit targets")
  endif()

  # This inventory is used only for validation, never as a compilation input.
  # CONFIGURE_DEPENDS makes adding an undeclared source trigger the audit.
  file(
    GLOB_RECURSE inventory CONFIGURE_DEPENDS
    RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    "*.cpp" "*.cu")
  foreach(source IN LISTS inventory)
    cmake_path(IS_PREFIX CMAKE_CURRENT_SOURCE_DIR "${CMAKE_BINARY_DIR}"
               NORMALIZE nested_build)
    cmake_path(IS_PREFIX CMAKE_BINARY_DIR
               "${CMAKE_CURRENT_SOURCE_DIR}/${source}" NORMALIZE build_source)
    if(nested_build
       AND build_source
       AND NOT CMAKE_BINARY_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
      list(REMOVE_ITEM inventory "${source}")
    endif()
  endforeach()
  _tllm_collect_kernel_build(all_targets build_directories
                             "${CMAKE_CURRENT_SOURCE_DIR}")
  list(APPEND all_targets ${ARG_TARGETS})
  list(REMOVE_DUPLICATES all_targets)
  set(delegated_inventory)
  set(delegated_build_directories)
  foreach(delegation IN LISTS ARG_DELEGATED_DIRECTORIES)
    string(REPLACE "=" ";" parts "${delegation}")
    list(LENGTH parts count)
    if(count GREATER 2)
      message(FATAL_ERROR "Invalid kernel delegation: ${delegation}")
    endif()
    list(GET parts 0 directory)
    set(build_directory "${directory}")
    if(count EQUAL 2)
      list(GET parts 1 build_directory)
    endif()
    if(NOT EXISTS
       "${CMAKE_CURRENT_SOURCE_DIR}/${build_directory}/CMakeLists.txt")
      message(FATAL_ERROR "Missing delegated kernel build: ${directory}")
    endif()
    get_filename_component(absolute_build_directory "${build_directory}"
                           ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(NOT absolute_build_directory IN_LIST build_directories)
      message(
        FATAL_ERROR "Delegated kernel build was not added: ${build_directory}")
    endif()
    list(APPEND delegated_build_directories "${absolute_build_directory}")
    foreach(source IN LISTS inventory)
      string(FIND "${source}" "${directory}/" prefix)
      if(prefix EQUAL 0)
        list(APPEND delegated_inventory "${source}")
      endif()
    endforeach()
  endforeach()

  set(audit_inventory ${inventory})
  list(REMOVE_ITEM audit_inventory ${delegated_inventory})
  # Delegate backend-internal architecture variants, but check any delegated
  # source also claimed by a component outside that backend.
  foreach(target IN LISTS all_targets)
    get_target_property(source_directory ${target} SOURCE_DIR)
    set(backend_target FALSE)
    foreach(directory IN LISTS delegated_build_directories)
      cmake_path(IS_PREFIX directory "${source_directory}" NORMALIZE
                 inside_backend)
      if(inside_backend)
        set(backend_target TRUE)
        break()
      endif()
    endforeach()
    if(backend_target AND NOT target IN_LIST ARG_TARGETS)
      continue()
    endif()
    get_target_property(sources ${target} SOURCES)
    foreach(source IN LISTS sources)
      if(source MATCHES "\\$<" OR NOT source MATCHES "\\.(cpp|cu)$")
        continue()
      endif()
      get_filename_component(absolute_source "${source}" ABSOLUTE BASE_DIR
                             "${source_directory}")
      file(RELATIVE_PATH relative_source "${CMAKE_CURRENT_SOURCE_DIR}"
           "${absolute_source}")
      if(relative_source IN_LIST inventory)
        list(APPEND audit_inventory "${relative_source}")
      endif()
    endforeach()
  endforeach()
  foreach(target IN LISTS all_targets)
    get_target_property(source_directory ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    foreach(source IN LISTS sources)
      if(source MATCHES "\\$<" OR NOT source MATCHES "\\.(cpp|cu)$")
        continue()
      endif()
      get_filename_component(absolute_source "${source}" ABSOLUTE BASE_DIR
                             "${source_directory}")
      file(RELATIVE_PATH relative_source "${CMAKE_CURRENT_SOURCE_DIR}"
           "${absolute_source}")
      if(NOT relative_source IN_LIST audit_inventory)
        continue()
      endif()
      string(SHA256 key "${relative_source}")
      if(DEFINED owner_${key} AND NOT owner_${key} STREQUAL target)
        message(
          FATAL_ERROR
            "Kernel source has multiple owners: ${relative_source}: ${owner_${key}}, ${target}"
        )
      endif()
      set(owner_${key} "${target}")
    endforeach()
  endforeach()

  list(REMOVE_ITEM inventory ${delegated_inventory})

  foreach(source IN LISTS ARG_DISABLED_SOURCES)
    if(NOT source IN_LIST inventory)
      message(
        FATAL_ERROR "Disabled kernel source is not in the inventory: ${source}")
    endif()
    string(SHA256 key "${source}")
    if(DEFINED owner_${key})
      message(
        FATAL_ERROR
          "Disabled kernel source has an owner: ${source}: ${owner_${key}}")
    endif()
    list(REMOVE_ITEM inventory "${source}")
  endforeach()

  foreach(source IN LISTS inventory)
    string(SHA256 key "${source}")
    if(NOT DEFINED owner_${key})
      message(
        FATAL_ERROR
          "Kernel source has no explicit owner: ${source}. Declare it in kernelComponents.cmake or residualKernelComponents.cmake, add its target or build directory to TARGETS or DELEGATED_DIRECTORIES in kernels/CMakeLists.txt, or explicitly list an inactive source in DISABLED_SOURCES."
      )
    endif()
  endforeach()
endfunction()
