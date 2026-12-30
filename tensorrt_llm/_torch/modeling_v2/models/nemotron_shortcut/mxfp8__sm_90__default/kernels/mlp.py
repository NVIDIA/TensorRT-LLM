# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel between the two rowwise W8A8 projections of the shared-expert MLP.

``_rowwise_relu2_quant_kernel`` does three steps in one program per row, each with the
arithmetic of its op. It adds the K splits of the up projection in split order with the scale
product of ``_rowwise_split_k_reduce_kernel``. It looks up the BF16 code in the relu2 table of
``clamped_relu2_table``. It quantizes the row for the down projection as
``vectorized_per_token_fp8_quant`` does (``w8a8._quantize_tokens_reference``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .w8a8 import TOKEN_SCALE_FLOOR, rowwise_split_partials

_FP8_MAX = 448.0
#: Widest row of one program: 2048 BF16 columns over eight warps.
RELU2_QUANT_MAX_BLOCK_N = 2048


@triton.jit
def _rowwise_relu2_quant_kernel(
    part_ptr,
    stride_ps,
    stride_pm,
    sx_ptr,
    sw_ptr,
    table_ptr,
    q_ptr,
    stride_qm,
    s_ptr,
    N,
    num_splits,
    BLOCK_N: tl.constexpr,
    FP8_MAX: tl.constexpr,
    SCALE_FLOOR: tl.constexpr,
):
    """q[m], s[m]: per-token E4M3 of h[m] = table[bits(bf16(sum_s part[s, m] * (sw * sx[m])))].

    The splits add in split order, as ``_rowwise_split_k_reduce_kernel`` adds them.

    The scale is max(amax / 448, SCALE_FLOOR) by a correctly rounded division. The kernel
    divides each value by it, saturates it to +-448 and rounds it to the nearest E4M3.
    """
    row = tl.program_id(0).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    ptrs = part_ptr + row * stride_pm + offs_n
    acc = tl.load(ptrs, mask=mask_n, other=0.0)
    for split in range(1, num_splits):
        acc += tl.load(ptrs + split * stride_ps, mask=mask_n, other=0.0)
    sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0)
    sx = tl.load(sx_ptr + row)
    h = (acc * (sw * sx)).to(tl.bfloat16)
    code = h.to(tl.uint16, bitcast=True).to(tl.int32)
    h = tl.load(table_ptr + code, mask=mask_n, other=0.0).to(tl.float32)
    amax = tl.max(tl.where(mask_n, tl.abs(h), 0.0), axis=0)
    scale = tl.maximum(libdevice.div_rn(amax, tl.zeros_like(amax) + FP8_MAX), SCALE_FLOOR)
    q = libdevice.div_rn(h, tl.zeros_like(h) + scale)
    q = tl.minimum(tl.maximum(q, -FP8_MAX), FP8_MAX).to(tl.float8e4nv)
    tl.store(q_ptr + row * stride_qm + offs_n, q, mask=mask_n)
    tl.store(s_ptr + row, scale)


def rowwise_relu2_quant(
    q_x: torch.Tensor,
    x_scales: torch.Tensor,
    weight: torch.Tensor,
    row_scales: torch.Tensor,
    out_features: int,
    num_splits: int,
    table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split up projection, relu2 table and per-token quantization of its output, in two launches.

    Same arguments as ``rowwise_small_m``, plus ``table``. ``out_features`` is at most
    RELU2_QUANT_MAX_BLOCK_N, and ``num_splits`` (the K splits of the up projection) at least 2.

    Args:
        table: [65536] BF16 ``clamped_relu2`` of every BF16 code (``relu2.relu2_table``).

    Returns:
        The [M, out_features] E4M3 rows and [M] FP32 scales that
        ``vectorized_per_token_fp8_quant`` gives for ``clamped_relu2_table`` of the up
        projection's BF16 output.
    """
    assert num_splits >= 2 and out_features <= RELU2_QUANT_MAX_BLOCK_N
    rows = q_x.shape[0]
    part = rowwise_split_partials(q_x, x_scales, weight, row_scales, out_features, num_splits)
    q = torch.empty((rows, out_features), dtype=torch.float8_e4m3fn, device=q_x.device)
    scales = torch.empty((rows,), dtype=torch.float32, device=q_x.device)
    _rowwise_relu2_quant_kernel[(rows,)](
        part,
        part.stride(0),
        part.stride(1),
        x_scales,
        row_scales,
        table,
        q,
        q.stride(0),
        scales,
        out_features,
        num_splits,
        BLOCK_N=triton.next_power_of_2(out_features),
        FP8_MAX=_FP8_MAX,
        SCALE_FLOOR=TOKEN_SCALE_FLOOR,
        num_warps=8,
    )
    return q, scales
