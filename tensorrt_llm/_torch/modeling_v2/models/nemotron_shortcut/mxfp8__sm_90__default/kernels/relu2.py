# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel of the clamped relu2 table: one lookup per BF16 code, bit for bit."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _bf16_table_kernel(x_ptr, table_ptr, y_ptr, numel, BLOCK: tl.constexpr):
    """``y = table[bits(x)]`` over contiguous BF16 ``x``."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < numel
    code = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.uint16, bitcast=True).to(tl.int32)
    tl.store(y_ptr + i, tl.load(table_ptr + code, mask=m), mask=m)
