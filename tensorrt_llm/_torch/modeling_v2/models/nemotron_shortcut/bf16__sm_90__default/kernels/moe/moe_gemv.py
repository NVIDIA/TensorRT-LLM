# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton GEMV kernels for routed BF16 experts on decode-sized batches.

Each (token, slot) pair is one program row. The up projection fuses the clamped
squared ReLU and the routing weight. The down projection writes one BF16 row per
slot without atomics. The slot sum adds the rows of a token in slot order in
FP32. Slots routed to another expert-parallel rank produce zero rows.
"""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def moe_up_gemv_kernel(
    x_ptr,
    x_stride,
    ids_ptr,
    scores_ptr,
    up_ptr,
    up_e_stride,
    up_n_stride,
    h_ptr,
    ep_offset,
    clamp,
    E_LOCAL: tl.constexpr,
    K_TOP: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """h[m] = bf16(bf16(relu(bf16(clamp * tanh(bf16(x[t] @ up[e].T) / clamp)))^2) * score[m]).

    `H % BK == 0` is required: the activation loads have no mask. Remote slots
    leave their `h` row unwritten; the down kernel does not read it.
    """
    m = tl.program_id(0)
    n_blk = tl.program_id(1)
    local_e = tl.load(ids_ptr + m) - ep_offset
    if local_e < 0 or local_e >= E_LOCAL:
        return
    t = m // K_TOP
    n_offs = n_blk * BN + tl.arange(0, BN)
    n_mask = n_offs < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    x_base = x_ptr + t.to(tl.int64) * x_stride
    w_base = (
        up_ptr + local_e.to(tl.int64) * up_e_stride + n_offs[:, None].to(tl.int64) * up_n_stride
    )
    for k0 in range(0, H, BK):
        k_offs = k0 + tl.arange(0, BK)
        xv = tl.load(x_base + k_offs).to(tl.float32)
        wv = tl.load(w_base + k_offs[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    score = tl.load(scores_ptr + m).to(tl.float32)
    y = acc.to(tl.bfloat16).to(tl.float32)
    limited = (clamp * libdevice.tanh(y / clamp)).to(tl.bfloat16).to(tl.float32)
    # By default tl.maximum returns 0.0 for a NaN input; torch.relu keeps the NaN.
    limited = tl.maximum(limited, 0.0, propagate_nan=tl.PropagateNan.ALL)
    squared = (limited * limited).to(tl.bfloat16).to(tl.float32)
    tl.store(h_ptr + m.to(tl.int64) * N + n_offs, (squared * score).to(tl.bfloat16), mask=n_mask)


@triton.jit
def moe_down_gemv_kernel(
    h_ptr,
    ids_ptr,
    down_ptr,
    down_e_stride,
    down_h_stride,
    slot_out_ptr,
    ep_offset,
    E_LOCAL: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
):
    """slot_out[m] = bf16(h[m] @ down[e].T), or zeros for a remote slot.

    `N % BN == 0` is required: the intermediate loads have no mask.
    """
    m = tl.program_id(0)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BH + tl.arange(0, BH)
    h_mask = h_offs < H
    out_base = slot_out_ptr + m.to(tl.int64) * H + h_offs
    local_e = tl.load(ids_ptr + m) - ep_offset
    if local_e < 0 or local_e >= E_LOCAL:
        tl.store(out_base, tl.zeros((BH,), dtype=tl.bfloat16), mask=h_mask)
        return
    acc = tl.zeros((BH,), dtype=tl.float32)
    row_base = h_ptr + m.to(tl.int64) * N
    w_base = (
        down_ptr
        + local_e.to(tl.int64) * down_e_stride
        + h_offs[:, None].to(tl.int64) * down_h_stride
    )
    for n0 in range(0, N, BN):
        n_offs = n0 + tl.arange(0, BN)
        hv = tl.load(row_base + n_offs).to(tl.float32)
        wv = tl.load(w_base + n_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(wv * hv[None, :], axis=1)
    tl.store(out_base, acc.to(tl.bfloat16), mask=h_mask)


@triton.jit
def moe_slot_sum_kernel(
    slot_out_ptr,
    out_ptr,
    K_TOP: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """out[t] = sum over slots k, in slot order, of fp32(slot_out[t * K_TOP + k])."""
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base = t * K_TOP
    for k in tl.static_range(K_TOP):
        acc += tl.load(slot_out_ptr + (base + k) * H + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + t * H + cols, acc, mask=mask)
