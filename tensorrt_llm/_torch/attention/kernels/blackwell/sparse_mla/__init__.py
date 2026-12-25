# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA generation attention over gathered E4M3 rows for 64 query heads, CuTe DSL, sm_103.

``kernel_gb300`` defines the TMA, sliding-window and global kernels. Launch them through ``launch_gb300``.
The ``kernel`` module holds shared
inline-PTX helpers. Nothing is re-exported, so importing the package does not load CUTLASS.
"""
