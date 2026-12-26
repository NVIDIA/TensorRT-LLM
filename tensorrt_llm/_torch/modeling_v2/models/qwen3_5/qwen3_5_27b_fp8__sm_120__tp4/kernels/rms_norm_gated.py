# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel of the gated RMSNorm (op: `ops/norm/rms_norm_gated.py`)."""

import triton
import triton.language as tl


@triton.jit
def rms_norm_gated_kernel(X, Z, W, Y, stride_x, stride_z_tok, stride_y, HV, eps, N: tl.constexpr):
    row = tl.program_id(0)
    tok = row // HV
    head = row % HV
    cols = tl.arange(0, N)
    x = tl.load(X + row * stride_x + cols).to(tl.float32)
    z = tl.load(Z + tok * stride_z_tok + head * N + cols).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    y = x * rstd * w * (z * tl.sigmoid(z))
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty))
