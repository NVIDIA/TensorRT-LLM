# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

# BOLT needs the relocation records emitted by --emit-relocs.
if(ENABLE_BOLT_COMPATIBLE)
  nanobind_add_module(_postproc FREE_THREADED NOSTRIP postproc.cpp)
else()
  nanobind_add_module(_postproc FREE_THREADED postproc.cpp)
endif()
target_compile_features(_postproc PRIVATE cxx_std_17)
