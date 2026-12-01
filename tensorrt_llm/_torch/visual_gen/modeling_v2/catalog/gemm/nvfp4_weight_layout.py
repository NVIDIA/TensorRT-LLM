# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight layouts the catalog NVFP4 GEMMs take: pure load-time byte permutations.

* `prepare_qkv` -- ``qkv_epi_fp8``'s weight: q, k, v rows concatenated, their scales
  concatenated and 128x4-swizzled again.
* `prepare_gate_up` -- ``gate_up_swiglu_nvfp4``'s weight: a ``[gate | up]`` NVFP4 weight (the
  usual fused gate/up projection) paired as ``[value (up), gate]`` rows and permuted within
  every 64-row group for the lane-local SwiGLU epilogue (`v2w_row_permutation`).

Inputs are NVFP4 weights ``[N, K/2]`` (packed E2M1) with 128x4-swizzled E4M3 scales, as the
NVFP4 loaders leave them.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — loads libth_common (block_scale_interleave)
from tensorrt_llm._torch.utils import unswizzle_sf

from ..quantization.nvfp4_reference import swizzled_sf_index


def as_uint8(t: torch.Tensor) -> torch.Tensor:
    """``t`` viewed as uint8 bytes (packed E2M1 and E4M3 scales are carried as uint8)."""
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def pack_swiglu_pairs(
    weight: torch.Tensor, linear_scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint ``[gate | up]`` rows -> adjacent ``[value (up), gate]`` pairs (row 2o =
    up_o, 2o + 1 = gate_o), the same permutation on the linear ``[N, K/16]`` scales."""
    n = weight.shape[0]
    if n % 128 or linear_scales.shape[0] != n:
        raise ValueError("NVFP4 SwiGLU requires aligned weight and block-scale rows")

    def pack(t: torch.Tensor) -> torch.Tensor:
        half = n // 2
        return torch.stack((t[half:], t[:half]), dim=1).reshape_as(t).contiguous()

    return pack(weight), pack(linear_scales)


def v2w_row_permutation(columns: int, device) -> torch.Tensor:
    """Source row of every prepared gate_up row: within each 64-row group, row 2s + e (pair
    slot s = q + 4r + 16nb of the epilogue, e = value / gate) takes the paired row
    2o + e of output o = 8q + 4nb + r."""
    if columns % 64:
        raise ValueError("gate_up rows must be a multiple of 64")
    p = torch.arange(64, device=device)
    e, s = p & 1, p >> 1
    q, r, nb = s & 3, (s >> 2) & 3, s >> 4
    local = 2 * (8 * q + 4 * nb + r) + e
    rows = torch.arange(columns, device=device)
    return (rows // 64) * 64 + local[rows % 64]


def permute_rows_v2w(
    weight: torch.Tensor, swizzled_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(weight, 128x4-swizzled scale) with rows reordered by `v2w_row_permutation`; a pure
    byte permutation."""
    w = as_uint8(weight)
    columns, half_k = w.shape
    kb = half_k * 2 // 16
    if columns % 128 or kb % 4:
        raise ValueError("gate_up must have N % 128 == 0 and K / 16 % 4 == 0")
    perm = v2w_row_permutation(columns, w.device)
    sf = as_uint8(swizzled_scale).reshape(-1)
    if sf.numel() != columns * kb:
        raise ValueError("gate_up scale is not the swizzled [N, K/16] buffer")
    idx = swizzled_sf_index(columns, kb, w.device)
    out_sf = torch.empty_like(sf)
    out_sf[idx] = sf[idx][perm]
    return w[perm].contiguous(), out_sf


def prepare_gate_up(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """gate_up as the SwiGLU-epilogue GEMM takes it: ``[value, gate]`` row pairs, scales
    re-swizzled, then the v2w row permutation. Returns (weight [N, K/2] uint8, swizzled
    scale 1-D uint8)."""
    w = as_uint8(weight.detach())
    n, half_k = w.shape
    linear = unswizzle_sf(as_uint8(weight_scale.detach()), n, half_k * 2)
    w, linear = pack_swiglu_pairs(w, linear)
    swizzled = torch.ops.trtllm.block_scale_interleave(as_uint8(linear).contiguous())
    return permute_rows_v2w(w, swizzled)


def prepare_qkv(
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    weight_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """q, k, v concatenated by rows with their scales unswizzled, concatenated and
    re-swizzled. Returns (weight [3W, K/2] uint8, swizzled scale 1-D uint8)."""
    ws = [as_uint8(w.detach()) for w in weights]
    linear = [
        unswizzle_sf(as_uint8(s.detach()), w.shape[0], w.shape[1] * 2)
        for w, s in zip(ws, weight_scales)
    ]
    weight = torch.cat(ws, dim=0).contiguous()
    scale = torch.ops.trtllm.block_scale_interleave(as_uint8(torch.cat(linear, dim=0)).contiguous())
    return weight, scale.reshape(-1)
