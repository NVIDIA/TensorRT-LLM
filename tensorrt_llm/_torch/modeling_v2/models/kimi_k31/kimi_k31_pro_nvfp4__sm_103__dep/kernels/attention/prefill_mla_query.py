# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 key absorption and FP8 packing for full PP4 prefill queries on SM103."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens"])
def _prefill_mla_query(
    nope,
    weight,
    pe,
    quant,
    padded_pe,
    tokens,
    q_row: tl.constexpr,
    q_head: tl.constexpr,
    pe_row: tl.constexpr,
    pe_head: tl.constexpr,
    padded_row: tl.constexpr,
    padded_head: tl.constexpr,
):
    pid = tl.program_id(0)
    head = pid % 96
    col_tile = pid // 96 % 4
    rows = (pid // (96 * 4)) * 128 + tl.arange(0, 128)
    cols = col_tile * 128 + tl.arange(0, 128)
    live = rows[:, None] < tokens

    acc = tl.full((128, 128), 0, tl.float32)
    for i in range(4):
        k = i * 32 + tl.arange(0, 32)
        a = tl.load(nope + head * q_head + rows[:, None] * q_row + k[None, :], live, 0.0)
        b = tl.load(weight + head * 512 * 128 + cols[:, None] * 128 + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    # The checkpoint path rounds the BMM to BF16 before saturating to E4M3.
    value = tl.clamp(
        acc.to(tl.bfloat16).to(tl.float32), -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL
    )
    dst = quant + rows[:, None] * (128 * 576) + head * 576
    tl.store(dst + cols[None, :], value.to(tl.float8e4nv), live)
    if head < 32:
        tl.store(dst + 96 * 576 + cols[None, :], tl.full((128, 128), 0, tl.float8e4nv), live)

    if col_tile == 0:
        c = tl.arange(0, 64)
        pos = tl.load(pe + head * pe_head + rows[:, None] * pe_row + c[None, :], live, 0.0)
        dst_pe = padded_pe + rows[:, None] * padded_row + head * padded_head + c[None, :]
        tl.store(dst_pe, pos, live)
        if head < 32:
            tl.store(dst_pe + 96 * padded_head, tl.full((128, 64), 0, tl.bfloat16), live)


def write_prefill_mla_query(
    nope: torch.Tensor,
    weight: torch.Tensor,
    pe: torch.Tensor,
    quant: torch.Tensor,
    padded_pe: torch.Tensor,
) -> None:
    """Absorb the 96 real heads, clear the 32 padding heads and stage BF16 positions for native RoPE.

    The caller supplies the selected rows, a contiguous BF16 [96, 512, 128] weight, and its
    contiguous FP8 [M, 128, 576] query. Both input parts and padded_pe have unit feature stride.
    Native RoPE writes the final 64 FP8 columns and appends KV after this call.
    """
    _prefill_mla_query[(triton.cdiv(nope.shape[0], 128) * 96 * 4,)](
        nope,
        weight,
        pe,
        quant,
        padded_pe,
        nope.shape[0],
        nope.stride(0),
        nope.stride(1),
        pe.stride(0),
        pe.stride(1),
        padded_pe.stride(0),
        padded_pe.stride(1),
        num_warps=4,
        num_stages=3,
    )
