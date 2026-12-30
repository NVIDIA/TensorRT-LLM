# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TF32 tensor-core router of the decode MoE with one cluster per (expert tile, 16-token row tile), for
`MIN_ROWS`..`MAX_ROWS` tokens.

The built-in `minimax_m3_router_tc` (`cpp/tensorrt_llm/kernels/minimaxM3/routerGemv.cu`) launches 8 clusters (one
per 16-expert tile) whatever the token count, and each cluster walks all M rows: its MMAs, reduction buffer, slice
mailbox and the NVFP4 activation all scale with M on the same 8 x CL CTAs. This ModelCore's
`minimax_m31_tp8_router_tc_rows` (`csrc/routerTcRowsSm103.cu`) runs a copy of that kernel whose grid is
`8 * CL * ceil(M / 16)`: cluster c takes expert tile `c % 8` and rows `[16 * (c / 8), 16 * (c / 8) + 16)`. Each
output element (row m, expert e) is computed by exactly the same instructions as in the built-in kernel, so the logits
and the NVFP4 activation rows are the built-in kernel's bit for bit; only the row partitioning differs.
"""

from __future__ import annotations

from typing import Optional

import torch

from ... import native_ops

# Row range served (inclusive); up to 16 rows is one row tile, which is the built-in kernel's own grid.
MIN_ROWS = 17
MAX_ROWS = 48


def serves(rows: int) -> bool:
    return MIN_ROWS <= rows <= MAX_ROWS


def router_tc_rows(
    x: torch.Tensor, w: torch.Tensor, sf_scale: Optional[torch.Tensor], use_pdl: bool
) -> Optional[tuple]:
    """`minimax_m3_router_tc`'s outputs from the row-tile kernel, or None (the caller runs the built-in router) when
    `x` is outside its rows. The caller has checked the operands as for the built-in kernel.
    """
    if not serves(x.shape[0]):
        return None
    return tuple(native_ops.minimax_m31_tp8_router_tc_rows(x, w, sf_scale, bool(use_pdl)))
