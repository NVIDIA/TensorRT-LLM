# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tp4 target's long-row top-16 select: the family ``kernels/m3_select_long_dsl`` in its default configuration
(384 threads per row, the deployed keys-per-thread classes)."""

from ...kernels import m3_select_long_dsl as _KERNEL

SELECT_THREADS = _KERNEL.SELECT_THREADS
ITEM_CLASSES = _KERNEL.ITEM_CLASSES
MAX_BLOCKS = _KERNEL.MAX_BLOCKS
TOPK = _KERNEL.TOPK
kernel_cache = _KERNEL.kernel_cache
kernel_key = _KERNEL.kernel_key
prebuild = _KERNEL.prebuild
select_long_dsl = _KERNEL.select_long_dsl

__all__ = [
    "ITEM_CLASSES",
    "MAX_BLOCKS",
    "SELECT_THREADS",
    "TOPK",
    "kernel_cache",
    "kernel_key",
    "prebuild",
    "select_long_dsl",
]
