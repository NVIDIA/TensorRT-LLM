# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`trtllm::silu_and_mul` (bf16 out, no output scale) launched with programmatic dependent launch (PDL).

The kernel is `tensorrt_llm/_torch/modules/swiglu.py`'s `silu_and_mul_kernel` with a PDL prologue: the same
1024-element blocks, launch grid and operation order, so its output is bit for bit
`torch.ops.trtllm.silu_and_mul(x, swiglu_limit=, swiglu_alpha=, swiglu_beta=)` (plain SwiGLU or MiniMax-M3's
SwiGLU-OAI gain, offset and clamp). It waits for its predecessor grid (`griddepcontrol.wait`) before its first load,
then releases its dependents at once; they still wait for this grid to complete before they read its output.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

BLOCK = 1024  # The stock kernel's BLOCK_SIZE.


@triton.jit
def _silu_and_mul_pdl_kernel(
    o_ptr,
    o_stride,
    x_ptr,
    x_stride,
    d,
    swiglu_limit: tl.constexpr,
    swiglu_alpha: tl.constexpr,
    swiglu_beta: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_SWIGLU_LIMIT: tl.constexpr,
) -> None:
    gdc_wait_with_memory_clobber()
    tl.extra.cuda.gdc_launch_dependents()
    i = tl.program_id(axis=0).to(tl.int64)
    j = tl.program_id(axis=1)
    o_row_ptr = o_ptr + o_stride * i
    x_row_ptr = x_ptr + x_stride * i
    offsets = j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < d
    a = tl.load(x_row_ptr + offsets, mask=mask).to(tl.float32)
    b = tl.load(x_row_ptr + offsets + d, mask=mask).to(tl.float32)
    if HAS_SWIGLU_LIMIT:
        a = tl.minimum(a, swiglu_limit)
        b = tl.clamp(b, -swiglu_limit, swiglu_limit)
    result = a * tl.sigmoid(swiglu_alpha * a) * (b + swiglu_beta)
    tl.store(o_row_ptr + offsets, result, mask=mask)


def silu_and_mul_pdl(
    x: torch.Tensor,
    swiglu_limit: Optional[float] = None,
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """`torch.ops.trtllm.silu_and_mul(x, swiglu_limit=..., swiglu_alpha=..., swiglu_beta=...)` for a bf16 [M, 2I]
    CUDA `x = [gate | up]` (M > 0) with unit column stride, as one PDL launch; None (nothing launched) otherwise."""
    if (
        not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() != 2
        or x.shape[1] % 2 != 0
        or x.shape[0] == 0
        or x.stride(1) != 1
    ):
        return None
    b, n = x.shape
    d = n // 2
    o = torch.empty((b, d), dtype=x.dtype, device=x.device)
    _silu_and_mul_pdl_kernel[(b, triton.cdiv(d, BLOCK))](
        o,
        o.stride(0),
        x,
        x.stride(0),
        d,
        swiglu_limit=swiglu_limit or 0.0,
        swiglu_alpha=swiglu_alpha if swiglu_alpha is not None else 1.0,
        swiglu_beta=swiglu_beta if swiglu_beta is not None else 0.0,
        BLOCK_SIZE=BLOCK,
        HAS_SWIGLU_LIMIT=swiglu_limit is not None and swiglu_limit > 0.0,
        launch_pdl=True,
    )
    return o
