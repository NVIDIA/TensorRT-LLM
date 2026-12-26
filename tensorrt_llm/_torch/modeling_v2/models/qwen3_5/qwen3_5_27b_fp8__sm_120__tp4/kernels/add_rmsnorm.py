# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel of the fused residual add and RMSNorm (op: `ops/norm/add_rmsnorm.py`)."""

import triton
import triton.language as tl


@triton.jit
def add_rmsnorm_kernel(X, R, W, Y, RO, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    h = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32) + tl.load(
        R + row * N + cols, mask=mask, other=0.0
    ).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(h * h, axis=0) / N + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + row * N + cols, (h * rstd * w).to(Y.dtype.element_ty), mask=mask)
    tl.store(RO + row * N + cols, h.to(RO.dtype.element_ty), mask=mask)
