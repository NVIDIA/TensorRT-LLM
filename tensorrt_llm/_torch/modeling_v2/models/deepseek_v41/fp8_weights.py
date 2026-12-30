# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load E4M3 projections without changing the checkpoint quantization."""

import torch
from torch import nn

from tensorrt_llm.quantization.utils.fp8_block_scales import ue8m0_codes

from .ops.moe.megamoe_shared_expert import megamoe_pack_shared_expert

BLOCK = 32


def grouped_o_a_parameters(
    rows: int, depth: int, *, native_k32: bool
) -> tuple[nn.Parameter, nn.Parameter]:
    """Allocate this rank's E4M3 projection and its linear K32 codes or block-128 multipliers."""
    weight = torch.empty(rows, depth, dtype=torch.float8_e4m3fn)
    if native_k32:
        scale = torch.empty(rows, depth // BLOCK, dtype=torch.uint8)
    else:
        scale = torch.empty(rows // 128, depth // 128, dtype=torch.float32)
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


def load_megamoe_shared(moe, weights: dict, prefix: str, device) -> None:
    """Pack the gate, up and down projections with the checkpoint block scales."""
    gate, up, down = (
        checkpoint_projection(weights, f"{prefix}shared_experts.{name}", device)
        for name in ("w1", "w3", "w2")
    )
    moe.set_shared(megamoe_pack_shared_expert(*gate, *up, *down, moe.cfg.swiglu_limit))
