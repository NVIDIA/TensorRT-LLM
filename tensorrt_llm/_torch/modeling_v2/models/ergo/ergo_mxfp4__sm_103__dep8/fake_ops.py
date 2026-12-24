# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shape inference for the DEP8 routed-expert operation."""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of


@torch.library.register_fake(f"{namespace_of(__name__)}::context_expert_layout")
def _context_expert_layout() -> list[int]:
    # A fake device cannot prove that all clusters can reside concurrently.
    return []


@torch.library.register_fake(f"{namespace_of(__name__)}::context_experts")
def _context_experts(
    buffers: list[torch.Tensor],
    rank: int,
    fc1_w: torch.Tensor,
    fc1_s: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_s: torch.Tensor,
    gamma: torch.Tensor,
    rows: int,
    eps: float,
    timeout_seconds: int,
) -> torch.Tensor:
    return fc1_w.new_empty((rows, 8192), dtype=torch.bfloat16)
