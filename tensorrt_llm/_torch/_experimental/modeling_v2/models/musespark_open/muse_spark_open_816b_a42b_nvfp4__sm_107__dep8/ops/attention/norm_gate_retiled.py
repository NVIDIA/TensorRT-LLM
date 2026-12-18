# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention output's per-head RMSNorm and BF16 sigmoid gate, 16 (row, head) pairs per program.

The built-in model runs this at up to 128 rows as ``_attention_norm_gate_kernel``: one
program per (row, head), 64 elements on 128 threads, so a decode step pays the launch of
``rows x 128`` tiny programs rather than their bytes. This kernel loads a ``[16, 64]``
tile per program with both inputs issued up front and is the same arithmetic, bit for
bit: the same loads, the same fp32 operations and roundings (the norm output rounded to
BF16, the sigmoid rounded to BF16, their product stored as BF16), and the sum of squares
added in the one-row kernel's order -- its PTX sums with a lane butterfly over each
32-channel half at distances 16, 8, 4, 2, 1 and then adds the two halves -- written here
as explicit pairwise sums over size-2 axes, so the tile layout cannot reorder it. A BF16
square is exact in fp32, so a contracted first level is the same sum.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

HEAD_DIM = 64
#: (row, head) pairs per program.
ROWS_PER_PROGRAM = 16
#: The built-in model runs its one-row kernel at up to this many rows; above it the CuTe
#: ``rmsnorm_gate`` (``rmsnorm_gate.py``) is the band.
MAX_ROWS = 128


@triton.jit
def _norm_gate_retiled_kernel(
    out,
    attention,
    gate,
    attention_stride,
    gate_token_stride,
    gate_head_stride,
    eps,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    tl.static_assert(HEAD_DIM == 64)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = row // HEADS
    head = row % HEADS
    offsets = tl.arange(0, HEAD_DIM)
    x = tl.load(
        attention + token[:, None] * attention_stride + head[:, None] * HEAD_DIM + offsets[None, :]
    ).to(tl.float32)
    g = tl.load(
        gate
        + token[:, None] * gate_token_stride
        + head[:, None] * gate_head_stride
        + offsets[None, :]
    ).to(tl.float32)
    s = x * x
    s = tl.sum(tl.reshape(s, (ROWS, 2, 2, 16)), axis=2)
    s = tl.sum(tl.reshape(s, (ROWS, 2, 2, 8)), axis=2)
    s = tl.sum(tl.reshape(s, (ROWS, 2, 2, 4)), axis=2)
    s = tl.sum(tl.reshape(s, (ROWS, 2, 2, 2)), axis=2)
    s = tl.sum(tl.reshape(s, (ROWS, 2, 2, 1)), axis=2)
    s = tl.sum(tl.reshape(s, (ROWS, 2)), axis=1)
    variance = s / HEAD_DIM
    normed = (x * tl.rsqrt(variance + eps)[:, None]).to(tl.bfloat16)
    sigmoid = tl.sigmoid(g).to(tl.bfloat16)
    result = normed.to(tl.float32) * sigmoid.to(tl.float32)
    tl.store(out + row[:, None] * HEAD_DIM + offsets[None, :], result)


def _gate_head_stride(gate: torch.Tensor) -> int:
    return gate.stride(1) if gate.ndim == 3 else HEAD_DIM


class NormGateRetiled(OpWrapper):
    """``out = bf16(bf16(rmsnorm(x)) * bf16(sigmoid(gate)))`` per 64-wide head.

    ``attention_output`` is ``[rows, heads * 64]`` BF16 with unit last stride; ``gate`` is
    ``[rows, heads * 64]`` or ``[rows, heads, 64]`` BF16 with unit last stride (the output
    gate the pre-attention prep split off); ``rmsnorm(x) = x * rsqrt(mean(x^2) + eps)``,
    weightless. Returns a fresh contiguous ``[rows, heads * 64]`` BF16 tensor.

    Fusion boundary: the attention op producing ``attention_output`` and the output
    projection consuming the result are outside.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one decode row (a rank holding one request)", spec=dict(rows=1)),
        Cell(why="a decode step of 32 requests (the workload)", spec=dict(rows=32)),
        Cell(why="the largest step of the band (128 rows)", spec=dict(rows=128)),
        Cell(
            why="NaN, infinity and zero heads: the payload bits match the one-row kernel's",
            spec=dict(rows=32, special=True),
        ),
        Cell(
            why="a [rows, heads, 64] gate with a padded head stride",
            spec=dict(rows=32, gate_3d=True),
        ),
    )

    note = """
    Bitwise the built-in ``_attention_norm_gate_kernel`` of
    ``modeling_musespark_open.py`` at every row count of its band (1..128), NaN payloads
    included; its test compares the two kernels' outputs bit for bit. The sum tree is the
    one-row kernel's as compiled by the image's Triton for sm_107; a different Triton may
    compile that kernel's sum in another order, and the test would show it.

    Called by the dep8 target's ``attention_norm_gate`` fast path on every attention
    output of 1..128 rows: decode steps and prefill CUDA-graph buckets of up to 128 rows.
    No PDL: the one-row kernel it replaces has none.
    """

    def __call__(
        self, attention_output: torch.Tensor, gate: torch.Tensor, eps: float, heads: int
    ) -> torch.Tensor:
        rows = attention_output.shape[0]
        out = torch.empty_like(attention_output, memory_format=torch.contiguous_format)
        if rows == 0:
            return out
        _norm_gate_retiled_kernel[(rows * heads // ROWS_PER_PROGRAM,)](
            out,
            attention_output,
            gate,
            attention_output.stride(0),
            gate.stride(0),
            _gate_head_stride(gate),
            eps,
            HEADS=heads,
            HEAD_DIM=HEAD_DIM,
            ROWS=ROWS_PER_PROGRAM,
            num_warps=4,
        )
        return out

    def reference(
        self, attention_output: torch.Tensor, gate: torch.Tensor, eps: float, heads: int
    ) -> torch.Tensor:
        """fp32, rounded to BF16 where the op rounds: the norm output, the sigmoid, the product."""
        rows = attention_output.shape[0]
        x = attention_output.reshape(rows, heads, HEAD_DIM).float()
        g = gate.reshape(rows, heads, HEAD_DIM).float()
        normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
        sigmoid = torch.sigmoid(g).to(torch.bfloat16)
        return (normed.float() * sigmoid.float()).to(torch.bfloat16).reshape(rows, heads * HEAD_DIM)

    def is_valid(
        self, attention_output: torch.Tensor, gate: torch.Tensor, eps: float, heads: int
    ) -> None:
        """Rows times heads must fill whole programs (no tail mask), and above 128 rows the
        built-in model's band is the CuTe kernel, whose bits this one does not claim."""
        rows = attention_output.shape[0]
        if (rows * heads) % ROWS_PER_PROGRAM:
            raise ValueError(
                f"norm_gate_retiled covers (row, head) pairs {ROWS_PER_PROGRAM} at a time; "
                f"{rows} x {heads} leaves a partial program"
            )
        if rows > MAX_ROWS:
            raise ValueError(f"norm_gate_retiled is the band of 1..{MAX_ROWS} rows, got {rows}")


norm_gate_retiled = NormGateRetiled()
