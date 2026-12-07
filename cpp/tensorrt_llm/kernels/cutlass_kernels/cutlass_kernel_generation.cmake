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

# Generate the internal CUTLASS kernel instantiations at configure time. The
# generator is looked up under python/ of the including directory. This file
# needs no CUDA compiler; tests/unittest/others/test_cutlass_generator_import.py
# includes it from a project without languages.

# The Python executable will only be defined if building with Torch support. If
# not, we need to find it here.
if(NOT Python3_EXECUTABLE)
  find_package(
    Python3
    COMPONENTS Interpreter
    REQUIRED)
endif()

set(cutlass_source_dir ${CMAKE_BINARY_DIR}/_deps/cutlass-src)
# The CUTLASS include paths use the same fixed directory, so an overridden
# location would mix the generator library and headers from different trees.
# Compare real paths: FETCHCONTENT_BASE_DIR is cached at the first configure, so
# a later configure through another spelling of the build path (such as a
# symlink) still fetches to the same directory.
if(DEFINED cutlass_SOURCE_DIR)
  file(REAL_PATH "${cutlass_SOURCE_DIR}" _cutlass_fetched_dir)
  file(REAL_PATH "${cutlass_source_dir}" _cutlass_read_dir)
  if(NOT _cutlass_fetched_dir STREQUAL _cutlass_read_dir)
    message(
      FATAL_ERROR
        "CUTLASS was fetched to ${cutlass_SOURCE_DIR}, but the build reads it "
        "from ${cutlass_source_dir}; FetchContent overrides of the CUTLASS "
        "location are not supported.")
  endif()
endif()
# Without the pinned package, the import below would fall back to any other
# cutlass_library on the Python path.
if(NOT EXISTS "${cutlass_source_dir}/python/cutlass_library/__init__.py")
  message(FATAL_ERROR "The pinned CUTLASS Python package was not found at "
                      "${cutlass_source_dir}/python/cutlass_library.")
endif()

set(GENERATE_KERNELS_SCRIPT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/python)
set_directory_properties(
  PROPERTIES CMAKE_CONFIGURE_DEPENDS
             ${GENERATE_KERNELS_SCRIPT_DIR}/generate_kernels.py)

set(INSTANTIATION_GENERATION_DIR
    ${CMAKE_CURRENT_BINARY_DIR}/cutlass_instantiations)

execute_process(
  WORKING_DIRECTORY ${GENERATE_KERNELS_SCRIPT_DIR}
  # Keep the generator library aligned with the pinned CUTLASS headers.
  COMMAND
    ${CMAKE_COMMAND} -E env --modify
    "PYTHONPATH=path_list_prepend:${cutlass_source_dir}/python" --
    ${Python3_EXECUTABLE} generate_kernels.py -a
    "${CMAKE_CUDA_ARCHITECTURES_ORIG}" -o ${INSTANTIATION_GENERATION_DIR}
  RESULT_VARIABLE _KERNEL_GEN_SUCCESS)

if(NOT _KERNEL_GEN_SUCCESS EQUAL 0)
  message(
    FATAL_ERROR
      "Failed to generate internal CUTLASS kernel instantiations due to ${_KERNEL_GEN_SUCCESS}."
  )
endif()
