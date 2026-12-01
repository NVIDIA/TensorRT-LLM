# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engram gate in one launch, one program per (token, stream) row (czie ``dsv41.engram_gate`` "onepass").

Ported from cz-inference-engine 04989526, ``recipes/deepseek_v41/kernels/engram.py``
(``_engram_onepass_kernel``), generalized to this target's calling convention
(``tensorrt_llm/_torch/modules/engram/functional.py::engram_gate``: per-stream ``[HC, D]`` norm
weights of any strides, ``add_residual``):

    rstd = rsqrt(mean(h^2) + eps) * rsqrt(mean(k^2) + eps)
    dot  = sum(h * (q_w * k_w) * k) * rstd * D^-0.5
    g    = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
    out  = bf16(h + g * v)        (add_residual; else bf16(g * v))

with h = hidden[t, c], k = kv[t, c*D:(c+1)*D], v = kv[t, HC*D:]. The three D-sums are Triton
tree reductions in registers; every elementwise op is one IEEE-rounded FP32 op as torch's CUDA
kernels do it (FMA contraction off, ``mean = sum * fl32(1/D)``, libdevice rsqrt / exp, ``sqrt_rn``,
``div_rn``). czie launches it with 16 warps at BLOCK 8192 (D = 5120).

Numerics class: *reordered* vs the torch reference (the three D-sums' order only). Versus this
target's existing ``_engram_gate_kernel`` (the same one-program-per-row design): reordered (a
different tl.sum tree: 8 warps there) plus approximation differences there (``/ D`` division,
approximate ``tl.rsqrt``, ``tl.sigmoid``); this port is the closer of the two to the reference's
elementwise rounding. Perf difference to expect: num_warps only. Measure before switching.
"""

from typing import Optional

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _engram_onepass_kernel(
    h_ptr, kv_ptr, q_ptr, k_ptr, out_ptr, sh_t, sh_c, skv_t, sq_c, sq_d, sk_c, sk_d, so_t, so_c, eps, scale,
    inv_d, HC: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, ADD_RESIDUAL: tl.constexpr,
):
    pid = tl.program_id(0)
    t = (pid // HC).to(tl.int64)
    c = pid % HC
    offs = tl.arange(0, BLOCK)
    m = offs < D
    hf = tl.load(h_ptr + t * sh_t + c * sh_c + offs, mask=m, other=0.0).to(tl.float32)
    kf = tl.load(kv_ptr + t * skv_t + c * D + offs, mask=m, other=0.0).to(tl.float32)
    w = tl.load(q_ptr + c * sq_c + offs * sq_d, mask=m, other=0.0).to(tl.float32) * tl.load(
        k_ptr + c * sk_c + offs * sk_d, mask=m, other=0.0
    ).to(tl.float32)
    mh = tl.sum(hf * hf, axis=0) * inv_d
    mk = tl.sum(kf * kf, axis=0) * inv_d
    sd = tl.sum((hf * w) * kf, axis=0)
    rstd = libdevice.rsqrt(mh + eps) * libdevice.rsqrt(mk + eps)
    dot = sd * rstd * scale
    mag = tl.sqrt_rn(tl.maximum(tl.abs(dot), 1e-6))
    neg = dot.to(tl.int32, bitcast=True) < 0  # copysign, including -0.0
    s = tl.where(neg, -mag, mag)
    g = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-s))
    v = tl.load(kv_ptr + t * skv_t + HC * D + offs, mask=m, other=0.0).to(tl.float32)
    if ADD_RESIDUAL:
        o = hf + g * v
    else:
        o = g * v
    tl.store(out_ptr + t * so_t + c * so_c + offs, o.to(out_ptr.dtype.element_ty), mask=m)


def engram_gate_onepass(
    hidden_states: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float,
    add_residual: bool = True,
) -> Optional[torch.Tensor]:
    """``engram_gate``'s contract (``[T, HC, D]`` out in the residual dtype), or None for inputs this
    kernel does not take (the caller keeps ``modules.engram.engram_gate``): CUDA BF16 hidden with unit
    inner stride, BF16 kv ``[T, (HC + 1) * D]`` with unit inner stride, ``[HC, D]`` (or ``[D]``) weights."""
    if hidden_states.dim() != 3 or not hidden_states.is_cuda:
        return None
    t, hc, d = hidden_states.shape
    if hidden_states.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16 or d > 65536:
        return None
    if kv.dim() != 2 or tuple(kv.shape) != (t, (hc + 1) * d) or kv.stride(-1) != 1 or hidden_states.stride(2) != 1:
        return None
    q = query_weight.expand(hc, d) if query_weight.dim() == 1 else query_weight
    k = key_weight.expand(hc, d) if key_weight.dim() == 1 else key_weight
    if tuple(q.shape) != (hc, d) or tuple(k.shape) != (hc, d):
        return None
    out = torch.empty(t, hc, d, dtype=hidden_states.dtype, device=hidden_states.device)
    if t == 0:
        return out
    block = triton.next_power_of_2(d)
    _engram_onepass_kernel[(t * hc,)](
        hidden_states, kv, q, k, out, hidden_states.stride(0), hidden_states.stride(1), kv.stride(0), q.stride(0),
        q.stride(1), k.stride(0), k.stride(1), out.stride(0), out.stride(1), float(np.float32(eps)),
        float(d**-0.5), float(np.float32(1.0) / np.float32(d)), HC=hc, D=d, BLOCK=block,
        ADD_RESIDUAL=add_residual, num_warps=16 if block >= 8192 else 8, enable_fp_fusion=False,
    )
    return out
