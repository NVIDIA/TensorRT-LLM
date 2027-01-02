# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): extends
# ../../mistral_large_4_nvfp4__sm_107__dep/kernels/moe/_moe_finalize_kernel.py with skip_empty and
# gdc_wait for SM103 DEP; sm_103 and sm_107 targets are maintained independently.
"""Triton kernel for weighted top-k MoE expert output finalization (SM103 DEP)."""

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
    SKIP_EMPTY: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        gdc_wait()
    if SKIP_EMPTY:
        any_valid = False
        for k in tl.static_range(TOPK):
            any_valid = any_valid | (tl.load(idx_ptr + row * TOPK + k) >= 0)
        if not any_valid:
            return
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        p = tl.load(idx_ptr + row * TOPK + k)
        w = tl.load(wts_ptr + row * TOPK + k).to(tl.float32)
        x = tl.load(perm_ptr + tl.maximum(p, 0).to(tl.int64) * perm_st + h, mask=p >= 0, other=0.0)
        acc = tl.where(p >= 0, acc + w * x.to(tl.float32), acc)
    tl.store(out_ptr + row * out_st + h, acc.to(tl.bfloat16))


@triton.jit
def moe_finalize_row_kernel(
    perm_ptr,  # bf16 [permuted rows, >= H], unit stride over H
    perm_st,
    idx_ptr,  # int32 [rows, TOPK]: permuted row of each (token, k), -1 when not this rank's
    wts_ptr,  # bf16 [rows, TOPK]
    out_ptr,  # bf16 [rows, H], unit stride over H
    out_st,
    HIDDEN: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_PDL: tl.constexpr,
    SKIP_EMPTY: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        gdc_wait()
    if SKIP_EMPTY:
        any_valid = False
        for k in tl.static_range(TOPK):
            any_valid = any_valid | (tl.load(idx_ptr + row * TOPK + k) >= 0)
        if not any_valid:
            return
    for c0 in tl.static_range(0, HIDDEN, BLOCK_H):
        h = c0 + tl.arange(0, BLOCK_H)
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for k in tl.static_range(TOPK):
            p = tl.load(idx_ptr + row * TOPK + k)
            if p >= 0:
                w = tl.load(wts_ptr + row * TOPK + k).to(tl.float32)
                x = tl.load(perm_ptr + p.to(tl.int64) * perm_st + h).to(tl.float32)
                acc += w * x
        tl.store(out_ptr + row * out_st + h, acc.to(tl.bfloat16))
