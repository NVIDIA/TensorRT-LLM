# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vectorized Triton strided BF16 -> contiguous FP16 cast for SM107 prefill queries."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from ._sm107_mma import is_sm107

# Diagnostic A/B switch (defaults on; set "0" to compare against PyTorch .to(float16, contiguous) in microbenchmarks).
_FAST_CAST = os.environ.get("TLLM_SHORTCUT_SM107_FAST_Q_F16_CAST", "1") == "1"


@triton.jit
def _strided_bf16_to_fp16_kernel(
    src_ptr,
    dst_ptr,
    T,
    C,
    src_stride_t,
    dst_stride_t,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    r = pid_t * BR + tl.arange(0, BR)
    c = pid_c * BC + tl.arange(0, BC)
    ok = (r[:, None] < T) & (c[None, :] < C)
    v = tl.load(
        src_ptr + r[:, None].to(tl.int64) * src_stride_t + c[None, :].to(tl.int64),
        mask=ok,
        other=0.0,
    )
    tl.store(
        dst_ptr + r[:, None].to(tl.int64) * dst_stride_t + c[None, :].to(tl.int64),
        v.to(tl.float16),
        mask=ok,
    )


def fast_bf16_to_fp16_contiguous(x: torch.Tensor) -> torch.Tensor:
    """Convert BF16 ``[T, ...]`` with contiguous trailing dims into contiguous FP16."""
    if x.numel() == 0:
        return torch.empty(x.shape, dtype=torch.float16, device=x.device)
    if (
        not _FAST_CAST
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim not in (2, 3)
        or x.stride(-1) != 1
        or (x.ndim == 3 and x.stride(1) != x.shape[2])
        or x.shape[0] < 64
        or not is_sm107(x.device)
    ):
        return x.to(torch.float16, memory_format=torch.contiguous_format)
    T = x.shape[0]
    C = x.shape[1] if x.ndim == 2 else x.shape[1] * x.shape[2]
    out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    BR = 8
    BC = 1024
    _strided_bf16_to_fp16_kernel[(triton.cdiv(C, BC), triton.cdiv(T, BR))](
        x,
        out,
        T,
        C,
        x.stride(0),
        C,
        BR=BR,
        BC=BC,
        num_warps=8,
    )
    return out
