# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weights of the selected experts in one launch, matching ``routing_weights`` bitwise.

After top-k selection on corrected logits, ATen reduces up to 32 selected sigmoid scores.
It uses ``half`` threads (the largest power of two not above top-k) in a halving butterfly order.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

MAX_TOPK = 32


@triton.jit
def _selected_weights(
    logits,
    ids,
    weights,
    indices,
    logit_stride,
    id_stride,
    TOPK: tl.constexpr,
    HALF: tl.constexpr,
    LEVELS: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 2 * HALF)
    live = lane < TOPK
    expert = tl.load(ids + row * id_stride + lane, mask=live, other=0)
    logit = tl.load(logits + row * logit_stride + expert, mask=live, other=0.0)
    # torch.sigmoid on FP32: 1 / (1 + expf(-x)) with an IEEE division.
    score = tl.where(live, tl.math.div_rn(1.0, 1.0 + libdevice.exp(-logit)), 0.0)
    if TOPK > 1:
        # Pairs at offsets half, half / 2, ..., 1. Every lane ends with the same sum.
        total = score
        for level in tl.static_range(LEVELS):
            total += tl.gather(total, lane ^ (HALF >> level), axis=0)
        weight = tl.math.div_rn(score, tl.max(total, axis=0) + 1e-20) * SCALE
    else:
        weight = score * SCALE
    tl.store(weights + row * TOPK + lane, weight, mask=live)
    tl.store(indices + row * TOPK + lane, expert.to(tl.int32), mask=live)


def supports_selected_weights(logits: torch.Tensor, ids: torch.Tensor) -> bool:
    """Return True when ``selected_weights_launch`` supports these inputs."""
    return bool(
        logits.is_cuda
        and logits.dtype == torch.float32
        and logits.ndim == 2
        and logits.stride(1) == 1
        and ids.device == logits.device
        and ids.dtype == torch.int64
        and ids.ndim == 2
        and ids.shape[0] == logits.shape[0]
        and ids.stride(1) == 1
        and 1 <= ids.shape[1] <= MAX_TOPK
    )


def selected_weights_launch(
    logits: torch.Tensor, ids: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(weights * scale, ids.int())`` for top-k ``ids``."""
    rows, topk = ids.shape
    weights = torch.empty((rows, topk), dtype=torch.float32, device=logits.device)
    indices = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    if rows:
        half = 1 << (topk.bit_length() - 1)
        _selected_weights[(rows,)](
            logits,
            ids,
            weights,
            indices,
            logits.stride(0),
            ids.stride(0),
            TOPK=topk,
            HALF=half,
            LEVELS=half.bit_length(),
            SCALE=float(scale),
            num_warps=1,
        )
    return weights, indices
