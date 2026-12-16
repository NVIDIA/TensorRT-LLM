# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reduce the FP32 router's consecutive K ranges in their original order."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_router_partials(p, y, count: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    element = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = element < count
    total = tl.load(p + element, mask=mask, other=0)
    for split in tl.static_range(1, PARTS):
        total = total + tl.load(p + split * count + element, mask=mask, other=0)
    tl.store(y + element, total, mask=mask)


def sum_router_partials(partials: torch.Tensor) -> torch.Tensor:
    parts, rows, cols = partials.shape
    assert parts in (2, 7)
    assert rows >= 1
    out = partials.new_empty((rows, cols))
    _sum_router_partials[(triton.cdiv(rows * cols, 256),)](
        partials, out, rows * cols, parts, 256, enable_fp_fusion=False
    )
    return out
