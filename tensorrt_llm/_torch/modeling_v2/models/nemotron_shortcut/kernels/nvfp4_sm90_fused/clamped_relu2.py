# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel for the clamped squared ReLU of the NVFP4 SM90 MLP blocks and shared experts."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def nvfp4_clamped_relu2_kernel(x_ptr, out_ptr, n, clamp, inv_clamp, BLOCK: tl.constexpr):
    """out = bf16(relu(bf16(clamp * tanh(x * inv_clamp)))^2) for BF16 x.

    `inv_clamp` is the FP32 rounding of the reciprocal of the clamp that the caller computes in
    double precision. torch divides a CUDA FP32 tensor by a Python scalar as the FP32 product with
    that value, so the quotient matches for every clamp; an FP32 division, or a product with a
    reciprocal computed in FP32, differs from it by one unit for some inputs.
    """
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    y = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    limited = (clamp * libdevice.tanh(y * inv_clamp)).to(tl.bfloat16).to(tl.float32)
    # By default tl.maximum returns 0.0 for a NaN input; torch.relu keeps the NaN.
    limited = tl.maximum(limited, 0.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(out_ptr + offs, (limited * limited).to(tl.bfloat16), mask=mask)
