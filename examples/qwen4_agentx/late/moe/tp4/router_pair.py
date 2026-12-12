# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-expert CTA with one activation load for both dots. Not registered with TensorRT-LLM."""

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default.ops.moe import (
    moe_front_router_quant__decode as router_quant,
)
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

AMAX_FLOOR = router_quant.AMAX_FLOOR
_scales = router_quant._scales


@triton.jit
def _pair(X, W, Y, Q, S, M: tl.constexpr, FLOOR: tl.constexpr):
    pair = tl.program_id(0)
    k = tl.arange(0, 512)[None, :]
    m = tl.arange(0, M)[:, None]
    # Only weights may be read ahead of the predecessor. There are four 512-column stripes.
    w = W + (2 * pair) * 2048 + k
    a0, a1 = tl.load(w), tl.load(w + 512)
    a2, a3 = tl.load(w + 1024), tl.load(w + 1536)
    b0, b1 = tl.load(w + 2048), tl.load(w + 2560)
    b2, b3 = tl.load(w + 3072), tl.load(w + 3584)
    gdc_wait_with_memory_clobber()
    tl.extra.cuda.gdc_launch_dependents()
    x = X + m * 2048 + k
    x0, x1 = tl.load(x).to(tl.float32), tl.load(x + 512).to(tl.float32)
    x2, x3 = tl.load(x + 1024).to(tl.float32), tl.load(x + 1536).to(tl.float32)
    a = ((x0 * a0 + x1 * a1) + x2 * a2) + x3 * a3
    b = ((x0 * b0 + x1 * b1) + x2 * b2) + x3 * b3
    dest = Y + tl.arange(0, M) * 256 + 2 * pair
    tl.store(dest, tl.sum(a, axis=1).to(tl.bfloat16))
    tl.store(dest + 1, tl.sum(b, axis=1).to(tl.bfloat16))
    if pair < 16 * M:
        row, group = pair // 16, pair % 16
        off = row * 2048 + group * 128 + tl.arange(0, 128)
        v = tl.load(X + off).to(tl.float32)
        peak = tl.full((128,), 0, tl.float32) + tl.maximum(tl.max(tl.abs(v), 0), FLOOR)
        gain, inv = _scales(peak)
        tl.store(Q + off, (v * gain).to(tl.float8e4nv))
        lane = tl.arange(0, 128)
        tl.store(S + group * M + row + 0 * lane, inv, mask=lane == 0)


def launch(x, router, logits, codes, scales):
    """Only separate contiguous buffers; use the public baseline's scale arithmetic."""
    m = x.shape[0]
    buffers = (x, router, logits, codes, scales)
    expected = ((m, 2048), (256, 2048), (m, 256), (m, 2048), (16, m))
    dtypes = (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float8_e4m3fn, torch.float32)
    if (
        m not in (1, 4)
        or not x.is_cuda
        or torch.cuda.get_device_capability(x.device) != (10, 3)
        or any(
            tuple(v.shape) != shape
            or v.device != x.device
            or v.dtype != dt
            or not v.is_contiguous()
            for v, shape, dt in zip(buffers, expected, dtypes)
        )
        or len({v.untyped_storage().data_ptr() for v in buffers}) != len(buffers)
    ):
        raise ValueError("requires separate contiguous SM103 router buffers")
    _pair[(128,)](x, router, logits, codes, scales, m, AMAX_FLOOR, num_warps=4, launch_pdl=True)
