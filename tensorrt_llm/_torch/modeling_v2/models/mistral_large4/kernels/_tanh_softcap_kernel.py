# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-launch SM103 FP32 tanh soft-cap Triton kernel preserving subnormal precision."""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _mul_rn(a, b):
    """fp32 product rounded to nearest with subnormals kept, matching PyTorch CUDA."""
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit(do_not_specialize=["numel", "cap", "inv_cap"])
def _tanh_softcap_fp32_kernel(
    x_ptr,
    out_ptr,
    numel,
    cap,
    inv_cap,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = _mul_rn(x, inv_cap)
    # libdevice tanhf flushes subnormals; for subnormal z, tanh(z) == z identically.
    t = tl.where(tl.abs(z) < 1.1754943508222875e-38, z, libdevice.tanh(z))
    tl.store(out_ptr + offs, _mul_rn(t, cap), mask=mask)


def tanh_softcap_fp32_triton(x: torch.Tensor, cap: float) -> torch.Tensor:
    """Single-launch ``cap * tanhf(x * fl(1 / cap))`` returning a contiguous fp32 tensor."""
    x_c = x.contiguous()
    out = torch.empty(x_c.shape, dtype=torch.float32, device=x_c.device)
    numel = x_c.numel()
    if numel == 0:
        return out
    block = 1024
    inv_cap = float(np.float32(1.0) / np.float32(cap))
    cap_f32 = float(np.float32(cap))
    _tanh_softcap_fp32_kernel[(triton.cdiv(numel, block),)](
        x_c,
        out,
        numel,
        cap_f32,
        inv_cap,
        BLOCK=block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
