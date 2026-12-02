# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT-LLM's 128x4-swizzled UE8M0 expert scales as the SM12x chain's weight-SF operand (index math only).

TensorRT-LLM stores each expert's ``[rows, K/32]`` UE8M0 scale bytes interleaved by ``block_scale_interleave``
(cpp/tensorrt_llm/kernels/quantization.cuh ``get_sf_out_offset_128x4``), rows padded to 128, columns to 4::

    byte (r, c) = (r / 128) * cols_p * 128 + (c / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + c % 4

which is CUTLASS's block-scaled SF atom ((32, 4), (SFVec, 4)) : ((16, 4), (0, 1)) tiled row-tile-major. The
FlashInfer kernels consume one int32 word per (weight row r, K step w of 128) = the four bytes c = 4w .. 4w + 3,
in that order; in the swizzle those four bytes are contiguous (c % 4 is the fastest index), so in int32 words::

    word (e, r, w) = e * rows_p * W + (r / 128) * 128 * W + w * 128 + (r % 32) * 4 + (r % 128) / 32

with W = K / 128. ``weight_sf_layout`` is that map as a CuTe (shape, stride) over the kernels' (rows, W, E)
coordinates; ``sf128x4_config`` builds the kernels' gmem SF tensor from it, so the kernels read the stored
tensor in place. For a fixed (row tile, w) the 128 words of the tile are one contiguous 512-byte run, permuted
within: ``smem_layout`` keeps that permutation in shared memory, so one TMA box of 128 rows is a plain 512-byte
copy and the MMA's per-row reads go through the same map.

No CUDA / CuTe imports here: the CPU test checks these maps against TensorRT-LLM's swizzle.
"""

from __future__ import annotations

import torch

#: Weight rows per swizzle atom: every weight-row tile the kernels load must start on, and span, whole atoms.
ROW_ATOM = 128
#: K elements per int32 SF word (4 UE8M0 scales of 32 elements each).
K_PER_WORD = 128


def _ceil_div(a, b):
    # Also used on CuTe DSL integers inside @cute.jit (only +, // and * on them).
    return (a + b - 1) // b


def weight_sf_layout(rows, k, num_experts):
    """(shape, stride) in int32 words of TensorRT-LLM's swizzled SF over the coordinates (row, K word, expert).

    shape (((32, 4), row_tiles), W, E), stride (((4, 1), 128 * W), 128, rows_p * W). ``rows`` / ``k`` may be
    CuTe DSL integers (dynamic): only +, // and * are applied to them."""
    row_tiles = _ceil_div(rows, ROW_ATOM)
    words = _ceil_div(k, K_PER_WORD)
    shape = (((32, 4), row_tiles), words, num_experts)
    stride = (((4, 1), ROW_ATOM * words), ROW_ATOM, ROW_ATOM * row_tiles * words)
    return shape, stride


def smem_layout(stages: int, stage_stride: int):
    """(shape, stride) of one 128-row weight-SF smem buffer: (((32, 4), 1, stages) : ((4, 1), 128, stage_stride)).

    Logical row r of a stage sits at word (r % 32) * 4 + r // 32: the order the 512-byte gmem run of the row tile
    already has, so the TMA box is a straight copy (FlashInfer's own layout is (128, 1, stages) : (1, 128, ...))."""
    assert stage_stride >= ROW_ATOM
    return ((32, 4), 1, stages), ((4, 1), ROW_ATOM, stage_stride)


def word_offset(e: int, r: int, w: int, rows: int, k: int) -> int:
    """int32 word of (expert e, weight row r, K word w): the closed form of ``weight_sf_layout``."""
    row_tiles, words = _ceil_div(rows, ROW_ATOM), _ceil_div(k, K_PER_WORD)
    return (e * row_tiles * ROW_ATOM * words + (r // ROW_ATOM) * ROW_ATOM * words + w * ROW_ATOM
            + (r % 32) * 4 + (r % ROW_ATOM) // 32)


def smem_word(r: int) -> int:
    """Word of logical row r (0 <= r < 128) inside one ``smem_layout`` stage."""
    return (r % 32) * 4 + r // 32


def weight_sf_operand(sf: torch.Tensor, num_experts: int, rows: int, k: int) -> torch.Tensor:
    """TensorRT-LLM's stored scale parameter (``w3_w1_weight_scale`` int32 [E, 2I, H/128] or ``w2_weight_scale``
    [E, H, I/128]; any dtype, contiguous, ``num_experts`` swizzled blocks of a [rows, k/32] byte matrix) as the
    kernels' operand: an int32 [E, rows_p, k/128] VIEW (no copy). The kernels take only its data pointer; the
    shape is checked here."""
    if k % K_PER_WORD:
        raise ValueError(f"k={k} is not a multiple of {K_PER_WORD}: the swizzle would pad the scale columns")
    if not sf.is_contiguous():
        raise ValueError("expert weight scales must be contiguous")
    rows_p = _ceil_div(rows, ROW_ATOM) * ROW_ATOM
    words = k // K_PER_WORD
    flat = sf.view(torch.uint8).reshape(-1)
    if flat.numel() != num_experts * rows_p * words * 4:
        raise ValueError(
            f"weight scales hold {flat.numel()} bytes, not {num_experts} x {rows_p} x {words} int32 words "
            f"(128x4-swizzled [rows={rows}, k/32={k // 32}] blocks)")
    if flat.data_ptr() % 16:
        raise ValueError("weight scales must be 16-byte aligned (TMA)")
    return flat.view(torch.int32).view(num_experts, rows_p, words)
