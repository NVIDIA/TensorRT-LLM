# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned Triton SwiGLU kernel for zero-alloc text-encoder execution and C++ handle binding."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def text_swiglu_kernel(
    output, x, scale, stride, width, QUANTIZED: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(x + row * stride + col, mask=col < width, other=0).to(tl.float32)
    up = tl.load(x + row * stride + width + col, mask=col < width, other=0).to(tl.float32)
    result = gate * tl.sigmoid(gate) * up
    if QUANTIZED:
        result = tl.clamp(result / tl.load(scale), -448.0, 448.0)
    tl.store(output + row * width + col, result, mask=col < width)
