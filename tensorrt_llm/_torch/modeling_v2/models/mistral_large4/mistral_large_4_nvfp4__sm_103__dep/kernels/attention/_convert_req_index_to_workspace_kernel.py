# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same code as
# ../../mistral_large_4_nvfp4__sm_107__dep/kernels/attention/_convert_req_index_to_workspace_kernel.py;
# sm_103 and sm_107 are tuned separately and sm_107 is not modified here, so the two copies are kept apart.
"""Triton kernel mapping request-local DSA KV indices into a multi-request context workspace."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def offset_kernel(
    req_ptr,  # int32 [rows]
    sel_ptr,  # int32 [rows, topk] (row stride sel_stride)
    sel_stride,
    off_ptr,  # int32 [requests]
    out_ptr,  # int32 [rows, topk] (row stride out_stride)
    out_stride,
    topk,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = c < topk
    off = tl.load(off_ptr + tl.load(req_ptr + r))
    sel = tl.load(sel_ptr + r * sel_stride + c, mask=live, other=-1)
    tl.store(out_ptr + r * out_stride + c, tl.where(sel >= 0, sel + off, sel), mask=live)
