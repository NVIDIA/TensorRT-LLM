# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

nanobind_add_module(_postproc FREE_THREADED postproc.cpp)
target_compile_features(_postproc PRIVATE cxx_std_17)
