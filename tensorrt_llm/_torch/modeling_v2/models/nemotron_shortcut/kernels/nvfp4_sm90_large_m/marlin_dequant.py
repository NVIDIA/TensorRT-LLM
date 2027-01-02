# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel that decodes rows of a dense Marlin NVFP4 weight to BF16.

`dequant_marlin_rows` reads the dense Marlin layout of ``nvfp4_marlin.repack_marlin_linear``
(int32 words ``[K_pad/16, 2*N_pad]``, S0E5M3 scale bytes ``[K_pad/16, N_pad]`` and the BF16
global scale ``[1]``, which is ``bf16(weight_scale_2) * 2^119``) and writes
``bf16(e2m1 * block scale * weight_scale_2)`` of the weight rows ``[row0, row0 + rows)`` and
the columns ``[0, size_k)`` into a row-major BF16 ``[rows, size_k]`` buffer.

The index map is the inverse of the plain-torch decoder ``nvfp4_marlin._dequant_marlin_nvfp4_2d``:

* weight row ``n`` and column ``k`` are in the int32 word
  ``((k // 16 * N_pad // 64 + n // 64) * 32 + lane) * 4 + (n % 64) // 16`` with
  ``lane = 4 * (n % 8) + (k % 8) // 2``, at nibble ``2 * ((n % 16) // 8) + (k % 16) // 8 + 4 * (k % 2)``;
* the block scale of ``(n, k)`` is in row ``k // 16`` and column ``(n // 64) * 64 + T(n % 64)`` of
  the scale bytes, where ``T`` inverts ``marlin_utils.marlin_permute_scales`` (whose permutation
  of 64 columns maps position ``8 * i + j`` to column ``i + 8 * j``) and then the pair swap
  ``[0, 2, 1, 3]`` of ``nvfp4_marlin_process_scales``.

A block whose E4M3 scale is subnormal (below 2^-6) decodes to zero, as in the Marlin kernels. The
products of the E2M1 value, the block scale and the global scale are exact in FP32; the only
rounding is the final cast to BF16.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["dequant_marlin_rows"]

#: Weight rows and columns of one program, and its warps: the fastest of five configurations
#: for every dense NVFP4 shape of the TP4 and attention-DP deployments in a single-H100
#: measurement of this kernel writing the row-major layout.
_BLOCK_N = 64
_BLOCK_K = 128
_NUM_WARPS = 4


@triton.jit
def _dequant_marlin_rows_kernel(
    words_ptr,
    scale_ptr,
    global_scale_ptr,
    out_ptr,
    row0,
    rows,
    size_k,
    n_tiles,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    r = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)[:, None]
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]
    mask = (r < rows) & (k < size_k)
    n = row0 + r
    kt = k // 16
    kr = k % 16
    nt = n // 64
    nr = n % 64
    w16 = nr % 16
    lane = (w16 % 8) * 4 + (kr % 8) // 2
    nibble = 2 * (w16 // 8) + kr // 8 + 4 * (kr % 2)
    word = tl.load(words_ptr + ((kt * n_tiles + nt) * 32 + lane) * 4 + nr // 16, mask=mask, other=0)
    # E2M1: sign bit 3, exponent bits 2..1, mantissa bit 0; exponent 0 is subnormal (0 or 0.5).
    nib = (word >> (4 * nibble)) & 0xF
    exponent = (nib & 7) >> 1
    mantissa = (nib & 1).to(tl.float32)
    power = tl.where(exponent == 3, 4.0, tl.where(exponent == 2, 2.0, 1.0))
    value = tl.where(exponent == 0, 0.5 * mantissa, power * (1.0 + 0.5 * mantissa))
    value = tl.where((nib & 8) != 0, -value, value)
    # Raw scale column of column nr of its 64-column group.
    c = 8 * (nr % 8) + nr // 8
    col = nt * 64 + c - c % 4 + (c % 2) * 2 + (c % 4) // 2
    raw = tl.load(scale_ptr + kt * (n_tiles * 64) + col, mask=mask, other=0).to(tl.int16)
    # Bits 14..7 of the FP16 value of scale * 2^7 (nvfp4_marlin_process_scales).
    block_scale = (raw << 7).to(tl.float16, bitcast=True).to(tl.float32) * 0.0078125
    block_scale = tl.where(block_scale < 0.015625, 0.0, block_scale)
    # The global scale carries a factor 2^119; 2^-119 removes it exactly.
    global_scale = tl.load(global_scale_ptr).to(tl.float32) * 1.504632769052528e-36
    tl.store(
        out_ptr + r * size_k + k, (value * block_scale * global_scale).to(tl.bfloat16), mask=mask
    )


def dequant_marlin_rows(
    weight: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    out: torch.Tensor,
    row0: int,
    rows: int,
    size_k: int,
) -> torch.Tensor:
    """Write weight rows ``[row0, row0 + rows)`` of a dense Marlin weight into ``out``.

    ``out`` is a contiguous BF16 ``[rows, size_k]`` tensor; the launch allocates nothing.
    """
    grid = (triton.cdiv(rows, _BLOCK_N), triton.cdiv(size_k, _BLOCK_K))
    _dequant_marlin_rows_kernel[grid](
        weight,
        scale.view(torch.uint8),
        global_scale,
        out,
        row0,
        rows,
        size_k,
        weight.shape[1] // 128,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        num_warps=_NUM_WARPS,
    )
    return out
