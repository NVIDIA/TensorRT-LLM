# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo's per-head RMS norm of q and k, in place on the fused qkv projection.

A row of the projection's output is this rank's q heads, then its k heads, then its v heads,
each `head_dim` wide. Every q head and every k head is normalized on its own:

    head = weight * head / rms(head)                       (eps), back to the activation dtype

with one fp32 `[head_dim]` weight for all q heads and another for all k heads. v is not read.
One program normalizes one head of one row, so the kernel replaces two slices, two norms, two
casts and the concatenation that would rebuild the row.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

# Warps per program. One program holds one head of `head_dim` values.
_HEAD_WARPS = 4


@triton.jit
def _qk_norm_kernel(
    qkv_ptr,  # [T, ROW] activation dtype: q heads, then k heads, then v; q and k normalized in place
    weight_ptr,  # [2, HEAD_DIM] fp32: the q weight, then the k weight
    eps,
    row_stride,
    pos_ptr,
    pos_stride,
    base,
    HEADS_Q: tl.constexpr,
    HEADS: tl.constexpr,  # q heads + k heads
    HEAD_DIM: tl.constexpr,
):
    """RMSNorm of one q or k head of one row, in place."""
    pid = tl.program_id(0)
    # 64-bit after the 32-bit division: `row * row_stride` passes 2**31 elements on a long
    # prefill step.
    row = (pid // HEADS).to(tl.int64)
    head = pid % HEADS
    offs = tl.arange(0, HEAD_DIM)
    ptr = qkv_ptr + row * row_stride + head * HEAD_DIM + offs
    x = tl.load(ptr).to(tl.float32)
    mean_square = tl.sum(x * x, axis=0) / HEAD_DIM
    which = tl.where(head < HEADS_Q, 0, HEAD_DIM)
    weight = tl.load(weight_ptr + which + offs)
    normed = x * tl.rsqrt(mean_square + eps) * weight
    if pos_ptr is not None:
        # Rotate the rounded head, as when the norm writes BF16 before RoPE reads it.
        value = normed.to(tl.bfloat16).to(tl.float32)
        partner = tl.gather(value, offs ^ 1, 0)
        pair = (offs // 2).to(tl.float32)
        pos = tl.load(pos_ptr + row * pos_stride).to(tl.float32)
        log_base = tl.inline_asm_elementwise(
            "lg2.approx.f32 $0, $1;", "=f,f", [base], dtype=tl.float32, is_pure=True, pack=1
        )
        exponent = pair * (log_base * (-2.0 / HEAD_DIM))
        freq = tl.inline_asm_elementwise(
            "ex2.approx.f32 $0, $1;", "=f,f", [exponent], dtype=tl.float32, is_pure=True, pack=1
        )
        theta = pos * freq
        cos = tl.inline_asm_elementwise(
            "cos.approx.f32 $0, $1;", "=f,f", [theta], dtype=tl.float32, is_pure=True, pack=1
        )
        sin = tl.inline_asm_elementwise(
            "sin.approx.f32 $0, $1;", "=f,f", [theta], dtype=tl.float32, is_pure=True, pack=1
        )
        # Round the partner product separately; contract only the cosine product and sum.
        ps = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [partner, sin],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        normed = tl.fma(value, cos, tl.where((offs & 1) == 1, ps, -ps))
    tl.store(ptr, normed)


class ErgoQkNorm(OpWrapper):
    """`qkv` `[T, (heads_q + heads_k + heads_v) * head_dim]` in the activation dtype,
    `qk_weight` `[2, head_dim]` fp32 (the q weight, then the k weight) -> `qkv`, its q and k
    heads normalized in place and, if positions are supplied, rotated in adjacent pairs after BF16 rounding."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a local TP16 layer with a replicated KV head",
            spec=dict(tokens=9, heads_q=4, heads_k=1, heads_v=1, head_dim=128, rotate=True),
        ),
        Cell(
            why="a local attention layer on a TP8 rank: normalize and rotate the verify rows",
            spec=dict(tokens=27, heads_q=8, heads_k=1, heads_v=1, head_dim=128, rotate=True),
        ),
        Cell(
            why="a prefill step on a TP4 rank: 16 q heads and 2 KV heads of 128",
            spec=dict(tokens=257, heads_q=16, heads_k=2, heads_v=2, head_dim=128),
        ),
        Cell(
            why="one decode token under attention DP: all 64 q heads and 8 KV heads",
            spec=dict(tokens=1, heads_q=64, heads_k=8, heads_v=8, head_dim=128),
        ),
        Cell(
            why="a TP8 rank: 8 q heads and one KV head",
            spec=dict(tokens=9, heads_q=8, heads_k=1, heads_v=1, head_dim=128),
        ),
    )

    note = """
    In place: the caller's tensor is the result, and the v heads are never touched. `head_dim`
    must be a power of two, which is what a program loads without a mask.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        qk_weight: torch.Tensor,
        eps: float,
        heads_q: int,
        heads_k: int,
        head_dim: int,
        *,
        position_ids: torch.Tensor | None = None,
        base: float = 1_000_000.0,
    ) -> torch.Tensor:
        heads = heads_q + heads_k
        _qk_norm_kernel[(qkv.shape[0] * heads,)](
            qkv,
            qk_weight,
            eps,
            qkv.stride(0),
            position_ids,
            position_ids.stride(0) if position_ids is not None else 0,
            base,
            HEADS_Q=heads_q,
            HEADS=heads,
            HEAD_DIM=head_dim,
            num_warps=_HEAD_WARPS,
        )
        return qkv

    def reference(
        self,
        qkv: torch.Tensor,
        qk_weight: torch.Tensor,
        eps: float,
        heads_q: int,
        heads_k: int,
        head_dim: int,
        *,
        position_ids: torch.Tensor | None = None,
        base: float = 1_000_000.0,
    ) -> torch.Tensor:
        """fp64 per head, rounded once to `qkv`'s dtype; a new tensor, `qkv` is not written."""
        tokens = qkv.shape[0]
        q_end, k_end = heads_q * head_dim, (heads_q + heads_k) * head_dim

        def norm(block: torch.Tensor, heads: int, weight: torch.Tensor) -> torch.Tensor:
            x = block.reshape(tokens, heads, head_dim).double()
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.double()
            x = x.to(qkv.dtype)
            if position_ids is not None:
                pairs = torch.arange(0, head_dim, 2, device=qkv.device, dtype=torch.float64)
                theta = position_ids.double()[:, None, None] * base ** (-pairs / head_dim)
                even, odd = x.double()[..., 0::2], x.double()[..., 1::2]
                cs, sn = theta.cos(), theta.sin()
                x = torch.stack((even * cs - odd * sn, odd * cs + even * sn), -1).to(qkv.dtype)
            return x.reshape(tokens, heads * head_dim)

        return torch.cat(
            [
                norm(qkv[:, :q_end], heads_q, qk_weight[0]),
                norm(qkv[:, q_end:k_end], heads_k, qk_weight[1]),
                qkv[:, k_end:],
            ],
            dim=1,
        )

    def is_valid(
        self,
        qkv: torch.Tensor,
        qk_weight: torch.Tensor,
        eps: float,
        heads_q: int,
        heads_k: int,
        head_dim: int,
        *,
        position_ids: torch.Tensor | None = None,
        base: float = 1_000_000.0,
    ) -> None:
        assert qkv.dim() == 2 and qkv.stride(1) == 1, "qkv is [T, row] with dense rows"
        assert qkv.shape[0] <= 1 or qkv.stride(0) >= qkv.shape[1], (
            "rows do not overlap: a program writes its head while the others read theirs"
        )
        assert qkv.shape[1] >= (heads_q + heads_k) * head_dim, (
            "a row holds the q heads, then the k heads, before anything else"
        )
        assert qk_weight.dtype == torch.float32 and qk_weight.shape == (2, head_dim), (
            "qk_weight is fp32 [2, head_dim]: the q weight, then the k weight"
        )
        assert qk_weight.is_contiguous(), (
            "the kernel reads the k weight head_dim after the q weight"
        )
        assert head_dim & (head_dim - 1) == 0, "head_dim is a power of two"
        if position_ids is not None:
            assert position_ids.shape == (qkv.shape[0],) and position_ids.device == qkv.device
            assert position_ids.dtype in (torch.int32, torch.int64)
            assert qkv.dtype == torch.bfloat16 and head_dim == 128 and base > 0


ergo_qk_norm = ErgoQkNorm()
