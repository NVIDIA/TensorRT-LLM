# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load E4M3 projections without changing the checkpoint quantization."""

import torch
from torch import nn

from tensorrt_llm.quantization.utils.fp8_block_scales import ue8m0_codes

BLOCK = 32


def grouped_o_a_parameters(rows: int, depth: int) -> tuple[nn.Parameter, nn.Parameter]:
    """Allocate this rank's E4M3 projection and its linear K32 codes."""
    weight = torch.empty(rows, depth, dtype=torch.float8_e4m3fn)
    scale = torch.empty(rows, depth // BLOCK, dtype=torch.uint8)
    return nn.Parameter(weight, requires_grad=False), nn.Parameter(scale, requires_grad=False)


def checkpoint_projection(weights: dict, stem: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the E4M3 weight [N, K] and the UE8M0 bytes of its 32x32 blocks."""
    weight, scale = weights[stem + ".weight"], weights[stem + ".scale"]
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn or weight.shape[1] % BLOCK:
        raise ValueError(f"{stem}: expected a matrix of E4M3 weights with K divisible by {BLOCK}")
    expected = tuple((size + BLOCK - 1) // BLOCK for size in weight.shape)
    if scale.shape != expected:
        raise ValueError(f"{stem}: expected scale shape {expected}, got {tuple(scale.shape)}")
    return weight.to(device), ue8m0_codes(scale).to(device)
