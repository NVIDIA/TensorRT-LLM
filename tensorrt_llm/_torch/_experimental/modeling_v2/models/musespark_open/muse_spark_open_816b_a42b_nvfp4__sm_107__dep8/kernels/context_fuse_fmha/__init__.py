# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host code of the context_fuse_fmha fast path: the cost model and the context route's FUSE-first
re-class (``route``), the kernel choice with its prepare / attend and device tables (``kernel``). The
JIT toolchain its library is built with is ``dispatch.JIT_TOOLCHAIN`` (``toolchain.jit_toolchain_available``)."""
