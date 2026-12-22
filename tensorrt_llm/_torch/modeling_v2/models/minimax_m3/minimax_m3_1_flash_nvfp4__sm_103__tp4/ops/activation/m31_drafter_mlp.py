# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter MLP forward (`DFlashWorker.enable_drafter_mlp`) with its `silu_and_mul` launched as a
programmatic dependent: the family's `silu_and_mul_pdl` (`minimax_m3/ops/activation/m31_silu_and_mul_pdl`), bit for
bit the stock `silu_and_mul`."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.activation.m31_silu_and_mul_pdl import (
    silu_and_mul_pdl,
)


def _plain_bf16_mlp(mlp) -> bool:
    """Whether `mlp` (a GatedMLP) takes the stock lines gate_up_proj -> `swiglu` (bf16) -> down_proj."""
    down = getattr(mlp, "down_proj", None)
    return bool(
        down is not None
        and getattr(mlp, "activation", None) is F.silu
        and not getattr(mlp, "split_gate_up", True)
        and not getattr(down, "has_fp8_qdq", False)
        and not getattr(down, "has_w4a8_nvfp4_fp8", False)
        and not mlp._can_fuse_gate_up_swiglu_fp4out()
        and not mlp._can_fuse_gate_up_swiglu()
        and not mlp._can_fuse_swiglu_fp8_quant()
        and not mlp._can_fuse_swiglu_nvfp4_quant()
    )


def drafter_mlp(mlp, x, final_all_reduce_params) -> Optional[torch.Tensor]:
    """`mlp(x, final_all_reduce_params=...)` of a drafter GatedMLP with its `silu_and_mul` launched with PDL, or
    None (nothing computed) where the stock MLP would not run gate_up_proj -> bf16 `swiglu` -> down_proj on `x`."""
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype != torch.bfloat16
        or x.dim() != 2
        or x.shape[0] == 0
        or not _plain_bf16_mlp(mlp)
    ):
        return None
    h1 = mlp.gate_up_proj(x)
    h2 = silu_and_mul_pdl(
        h1,
        swiglu_limit=mlp.swiglu_limit,
        swiglu_alpha=mlp.swiglu_alpha,
        swiglu_beta=mlp.swiglu_beta,
    )
    if h2 is None:
        return None
    return mlp.down_proj(h2, all_reduce_params=final_all_reduce_params, layer_idx=mlp.layer_idx)
