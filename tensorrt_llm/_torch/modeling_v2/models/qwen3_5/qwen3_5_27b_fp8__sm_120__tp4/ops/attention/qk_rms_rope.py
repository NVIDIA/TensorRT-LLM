# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-head RMS normalization and NeoX rotary embedding of the DFlash drafter's q and k (Triton, fp32).

Call signature::

    qk_rms_rope(qkv, q_weight, k_weight, cos, sin, eps, heads, kv_heads) -> (q, k)

``qkv`` ``[rows, heads * D + kv_heads * D + ...]`` bf16 with unit column stride (q columns first, then k; any columns
after k are not read), ``q_weight`` / ``k_weight`` ``[D]``, ``cos`` / ``sin`` ``[rows, D / 2]`` fp32
contiguous. Each head
row is normalized in fp32 and scaled by its weight (plain ``w``), rounded to bf16, then rotated
(NeoX halves) in fp32 and
rounded again. Returns new contiguous ``q [rows, heads, D]`` and ``k [rows, kv_heads, D]``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


@triton.jit
def _kernel(QKV, QW, KW, COS, SIN, Q, K, stride_qkv, HQ, eps, HD: tl.constexpr):
    row = tl.program_id(0)
    h = tl.program_id(1)
    HALF: tl.constexpr = HD // 2
    cols = tl.arange(0, HALF)
    is_q = h < HQ
    src = QKV + row * stride_qkv + h * HD  # q heads, then k heads, are contiguous column blocks
    a = tl.load(src + cols).to(tl.float32)
    b = tl.load(src + HALF + cols).to(tl.float32)
    rstd = tl.rsqrt((tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)) / HD + eps)
    wa = tl.where(is_q, tl.load(QW + cols).to(tl.float32), tl.load(KW + cols).to(tl.float32))
    wb = tl.where(
        is_q, tl.load(QW + HALF + cols).to(tl.float32), tl.load(KW + HALF + cols).to(tl.float32)
    )
    na = (a * rstd * wa).to(tl.bfloat16).to(tl.float32)
    nb = (b * rstd * wb).to(tl.bfloat16).to(tl.float32)
    c = tl.load(COS + row * HALF + cols)
    s = tl.load(SIN + row * HALF + cols)
    oa = (na * c - nb * s).to(tl.bfloat16)
    ob = (nb * c + na * s).to(tl.bfloat16)
    if is_q:
        dst = Q + (row * HQ + h) * HD
    else:
        dst = K + (row * (tl.num_programs(1) - HQ) + (h - HQ)) * HD
    tl.store(dst + cols, oa)
    tl.store(dst + HALF + cols, ob)


class QkRmsRope(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP4 shard of the drafter, one block of 8 rows",
            spec=dict(rows=8, heads=8, kv_heads=2, head_dim=128, extra=2 * 256),
        ),
        Cell(
            why="eight requests of 8 rows (64 rows)",
            spec=dict(rows=64, heads=8, kv_heads=2, head_dim=128, extra=2 * 256),
        ),
        Cell(
            why="one row, no columns after k",
            spec=dict(rows=1, heads=8, kv_heads=2, head_dim=128, extra=0),
        ),
    )

    note = """
    Metadata consumed: none. One program per (row, head). Preconditions (is_valid): bf16 qkv with unit column stride
    and at least (heads + kv_heads) * D columns, weights [D], cos / sin fp32 [rows, D / 2] contiguous, D even.
    Numerics: fp32, the normalized head rounded to bf16 before the rotation (as a separate norm then rope would),
    one more rounding after it; within the default bf16 band of the fp32 reference.
    """

    def __call__(self, qkv, q_weight, k_weight, cos, sin, eps: float, heads: int, kv_heads: int):
        rows, hd = qkv.shape[0], q_weight.shape[0]
        q = torch.empty(rows, heads, hd, dtype=qkv.dtype, device=qkv.device)
        k = torch.empty(rows, kv_heads, hd, dtype=qkv.dtype, device=qkv.device)
        _kernel[(rows, heads + kv_heads)](
            qkv, q_weight, k_weight, cos, sin, q, k, qkv.stride(0), heads, eps, HD=hd, num_warps=1
        )
        return q, k

    def reference(self, qkv, q_weight, k_weight, cos, sin, eps: float, heads: int, kv_heads: int):
        rows, hd = qkv.shape[0], q_weight.shape[0]

        def one(x, w):
            xf = x.float()
            y = (
                (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float())
                .to(x.dtype)
                .float()
            )
            x1, x2 = y.chunk(2, dim=-1)
            c, s = cos.view(rows, 1, -1), sin.view(rows, 1, -1)
            return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)

        q = one(qkv[:, : heads * hd].reshape(rows, heads, hd), q_weight)
        k = one(qkv[:, heads * hd : (heads + kv_heads) * hd].reshape(rows, kv_heads, hd), k_weight)
        return q, k

    def is_valid(
        self, qkv, q_weight, k_weight, cos, sin, eps: float, heads: int, kv_heads: int
    ) -> None:
        hd = q_weight.shape[0]
        assert qkv.dim() == 2 and qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1
        assert qkv.shape[1] >= (heads + kv_heads) * hd and hd % 2 == 0 and k_weight.shape == (hd,)
        assert (
            cos.shape == (qkv.shape[0], hd // 2)
            and cos.dtype == torch.float32
            and cos.is_contiguous()
        )
        assert sin.shape == cos.shape and sin.dtype == torch.float32 and sin.is_contiguous()


qk_rms_rope = QkRmsRope()
