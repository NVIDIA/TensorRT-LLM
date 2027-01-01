# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch geometry of ATen's CUDA row reductions.

A fused kernel matches the bits of ``x.square().mean(-1)`` only if it adds the squares in
ATen's order. For a contiguous FP32 ``[rows, width]`` input reduced over the last dimension,
``setReduceConfig`` gives each row ``block`` threads. Thread ``t`` accumulates the four-wide
vectors ``t, t + block, ...`` in four per-lane sums, combines them in lane order, and the
block then adds pairs at halving offsets (a shared-memory tree down to one warp, then warp
shuffles). The block width depends on the number of rows, so the order does too.
"""

import numpy as np

_MAX_THREADS = 512  # ATen's reduction CTA size for real types
VECTOR = 4  # elements per vectorized load of an FP32 reduction


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def vectorized_row_block(rows: int, width: int) -> int | None:
    """Threads that share one row's FP32 sum, or None outside the single-block vectorized form.

    ATen vectorizes rows of at least 128 elements. Rows long enough to be split across warps
    or blocks are left to ATen.
    """
    if rows < 1 or width < 128 or width % VECTOR:
        return None
    dim0, dim1 = width // VECTOR, rows
    dim0_pow2 = _last_pow2(dim0) if dim0 < _MAX_THREADS else _MAX_THREADS
    dim1_pow2 = _last_pow2(dim1) if dim1 < _MAX_THREADS else _MAX_THREADS
    block_width = min(dim0_pow2, 32)
    block_height = min(dim1_pow2, _MAX_THREADS // block_width)
    block_width = min(dim0_pow2, _MAX_THREADS // block_height)
    values_per_thread = -(-width // block_width)
    if values_per_thread >= min(block_height * 16, 256):
        return None
    return block_width


def mean_factor(rows: int, width: int) -> float:
    """``MeanOps`` multiplies the sum by ``float(outputs) / numel``, computed in FP32."""
    return float(np.float32(rows) / np.float32(rows * width))
