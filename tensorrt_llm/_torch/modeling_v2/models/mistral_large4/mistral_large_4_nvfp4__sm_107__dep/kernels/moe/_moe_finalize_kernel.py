# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel for weighted top-k MoE expert output finalization (SM107 DEP)."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait


@triton.jit
def moe_finalize_kernel(
    perm_ptr,  # bf16 [permuted rows, >= H], unit stride over H
    perm_st,
    idx_ptr,  # int32 [rows, TOPK]: permuted row of each (token, k), -1 when not this rank's
    wts_ptr,  # bf16 [rows, TOPK]
    out_ptr,  # bf16 [rows, H], unit stride over H
    out_st,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    if USE_PDL:
        gdc_wait()
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        p = tl.load(idx_ptr + row * TOPK + k)
        w = tl.load(wts_ptr + row * TOPK + k).to(tl.float32)
        x = tl.load(perm_ptr + tl.maximum(p, 0).to(tl.int64) * perm_st + h, mask=p >= 0, other=0.0)
        acc = tl.where(p >= 0, acc + w * x.to(tl.float32), acc)
    tl.store(out_ptr + row * out_st + h, acc.to(tl.bfloat16))
