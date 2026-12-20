# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDN post-conv step of the FlashInfer prefill: split, q/k L2 norm and gates in one Triton launch.

Call signature::

    gdn_post_conv(conv_out_t, a, b, A_log, dt_bias, num_k_heads, head_k_dim, num_v_heads, head_v_dim)
        -> (q, k, v, alpha, beta)

``conv_out_t`` ``[qkv_dim, T]`` is the conv output as the channel-last view of a token-major ``[T, qkv_dim]`` buffer
(any strides; the kernel reads them). ``a`` and ``b`` ``[T, HV]`` are the raw projections (row-strided views are fine).
Returns contiguous ``q, k`` ``[1, T, H, K]`` (L2-normalized, bf16), ``v`` ``[1, T, HV, V]``, ``alpha = exp(g)``
``[1, T, HV]`` fp32 (the FlashInfer decay convention) and ``beta = sigmoid(b)`` ``[1, T, HV]`` fp32.
This is Modeling V1's `fused_gdn_post_conv` with `g_linear=True` and no decode rows.
"""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.gdn_post_conv import gdn_post_conv_kernel

L2_NORM_EPS = 1e-6
SOFTPLUS_THRESHOLD = 20.0


class GdnPostConv(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    # spec: tokens; wide_ab (a and b are column slices of a wider projection, as in the model).
    CELLS: tuple[Cell, ...] = (
        Cell(why="one token", spec=dict(tokens=1, wide_ab=False)),
        Cell(
            why="a token count that is not a multiple of the 16-token block",
            spec=dict(tokens=37, wide_ab=False),
        ),
        Cell(
            why="a and b are row-strided slices of the projection",
            spec=dict(tokens=100, wide_ab=True),
        ),
        Cell(why="one 8192-token chunk", spec=dict(tokens=8192, wide_ab=True)),
    )

    note = """
    Metadata consumed: none (the rows are the step's context tokens). Preconditions: TP4 geometry, 4 key heads and
    12 value heads of 128, bf16 conv output, bf16 a and b, bf16 or fp32 A_log and dt_bias.
    Numerics: q, k and v are copies (q and k scaled by the fp32 inverse norm, rounded once to bf16); alpha and beta
    are fp32 and equal the fp64 reference within fp32 rounding. The softplus is `log(1 + exp(x))` as in Modeling V1.
    """

    def __call__(
        self,
        conv_out_t,
        a,
        b,
        A_log,
        dt_bias,
        num_k_heads: int,
        head_k_dim: int,
        num_v_heads: int,
        head_v_dim: int,
    ):
        num_tokens = conv_out_t.shape[1]
        dev, dtype = conv_out_t.device, conv_out_t.dtype
        q = torch.empty((1, num_tokens, num_k_heads, head_k_dim), dtype=dtype, device=dev)
        k = torch.empty_like(q)
        v = torch.empty((1, num_tokens, num_v_heads, head_v_dim), dtype=dtype, device=dev)
        alpha = torch.empty((1, num_tokens, num_v_heads), dtype=torch.float32, device=dev)
        beta = torch.empty_like(alpha)
        if num_tokens == 0:
            return q, k, v, alpha, beta
        block_tokens = 16
        grid = (triton.cdiv(num_tokens, block_tokens), num_k_heads + num_v_heads)
        gdn_post_conv_kernel[grid](
            conv_out_t,
            a,
            b,
            A_log,
            dt_bias,
            q,
            k,
            v,
            alpha,
            beta,
            num_tokens,
            conv_out_t.stride(1),
            conv_out_t.stride(0),
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            L2_NORM_EPS,
            SOFTPLUS_THRESHOLD,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            block_tokens,
            triton.next_power_of_2(head_k_dim),
            triton.next_power_of_2(head_v_dim),
            num_warps=4,
            num_stages=2,
        )
        return q, k, v, alpha, beta

    def reference(
        self,
        conv_out_t,
        a,
        b,
        A_log,
        dt_bias,
        num_k_heads: int,
        head_k_dim: int,
        num_v_heads: int,
        head_v_dim: int,
    ):
        """`(q, k, v, alpha, beta)` in fp64 with the shapes of `__call__`."""
        dt = torch.float64
        x = conv_out_t.t().to(dt)  # [T, qkv_dim]
        kd, vd = num_k_heads * head_k_dim, num_v_heads * head_v_dim
        q, k, v = x[:, :kd], x[:, kd : 2 * kd], x[:, 2 * kd : 2 * kd + vd]
        q = q.reshape(-1, num_k_heads, head_k_dim)
        k = k.reshape(-1, num_k_heads, head_k_dim)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + L2_NORM_EPS)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + L2_NORM_EPS)
        v = v.reshape(-1, num_v_heads, head_v_dim)
        gate = -A_log.to(dt).exp() * torch.nn.functional.softplus(a.to(dt) + dt_bias.to(dt))
        return q[None], k[None], v[None], gate.exp()[None], torch.sigmoid(b.to(dt))[None]

    def is_valid(
        self, conv_out_t, a, b, A_log, dt_bias, num_k_heads, head_k_dim, num_v_heads, head_v_dim
    ) -> None:
        assert conv_out_t.shape[0] == 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
        assert a.shape == b.shape == (conv_out_t.shape[1], num_v_heads)
        assert A_log.numel() == dt_bias.numel() == num_v_heads
        assert num_v_heads % num_k_heads == 0


gdn_post_conv = GdnPostConv()
