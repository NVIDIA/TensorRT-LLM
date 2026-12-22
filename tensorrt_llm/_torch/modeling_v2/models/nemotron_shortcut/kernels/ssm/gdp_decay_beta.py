# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernel for Gated Delta Product log-decay, linear decay, and sigmoid beta."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _gdp_decay_beta_kernel(
    time_ptr,
    beta_ptr,
    a_log_ptr,
    dt_bias_ptr,
    log_decay_ptr,
    g_lin_ptr,
    beta_out_ptr,
    t_rows,
    time_stride,
    beta_stride,
    g_clamp,
    H: tl.constexpr,
    M: tl.constexpr,
    BLOCK_T: tl.constexpr,
    H_PAD: tl.constexpr,
    MH_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < t_rows
    h = tl.arange(0, H_PAD)
    h_mask = h < H
    a = tl.exp(tl.load(a_log_ptr + h, mask=h_mask, other=0.0).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + h, mask=h_mask, other=0.0).to(tl.float32)
    tm = tl.load(
        time_ptr + t[:, None] * time_stride + h[None, :],
        mask=t_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    z = tm + dt_b[None, :]
    sp = tl.where(z > 20.0, z, libdevice.log1p(tl.exp(tl.minimum(z, 20.0))))
    ld = -a[None, :] * sp
    if g_clamp > 0.0:
        ld = tl.maximum(ld, -g_clamp)
    gl = tl.exp(ld)
    out_off = t[:, None] * H + h[None, :]
    tl.store(log_decay_ptr + out_off, ld, mask=t_mask[:, None] & h_mask[None, :])
    tl.store(g_lin_ptr + out_off, gl, mask=t_mask[:, None] & h_mask[None, :])
    mh = tl.arange(0, MH_PAD)
    mh_mask = mh < (M * H)
    bv = tl.load(
        beta_ptr + t[:, None] * beta_stride + mh[None, :],
        mask=t_mask[:, None] & mh_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    bs = 1.0 / (1.0 + tl.exp(-bv))
    tl.store(
        beta_out_ptr + t[:, None] * (M * H) + mh[None, :],
        bs,
        mask=t_mask[:, None] & mh_mask[None, :],
    )


def launch_gdp_decay_beta(
    time: torch.Tensor,
    beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    g_clamp: float,
    m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (log_decay [T, H], exp(log_decay) [T, H], sigmoid(beta) [T, M, H]) in one launch."""
    t_rows, heads = time.shape
    dev = time.device
    log_decay = torch.empty((t_rows, heads), dtype=torch.float32, device=dev)
    g_lin = torch.empty((t_rows, heads), dtype=torch.float32, device=dev)
    beta_out = torch.empty((t_rows, m * heads), dtype=beta.dtype, device=dev)
    if t_rows == 0:
        return log_decay, g_lin, beta_out.view(0, m, heads)
    block_t = 16
    _gdp_decay_beta_kernel[(triton.cdiv(t_rows, block_t),)](
        time,
        beta,
        a_log,
        dt_bias,
        log_decay,
        g_lin,
        beta_out,
        t_rows,
        time.stride(0),
        beta.stride(0),
        float(g_clamp),
        H=heads,
        M=m,
        BLOCK_T=block_t,
        H_PAD=triton.next_power_of_2(heads),
        MH_PAD=triton.next_power_of_2(m * heads),
        num_warps=4,
    )
    return log_decay, g_lin, beta_out.view(t_rows, m, heads)
