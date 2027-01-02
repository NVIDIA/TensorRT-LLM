# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shape inference for the native Ergo routed-expert operations."""

import torch


def expert_layout() -> list[int]:
    # A fake device cannot prove that all clusters can reside concurrently.
    return []


def routed_experts(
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


def routed_and_shared_experts(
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
    x: torch.Tensor,
    shared_up: torch.Tensor,
    shared_down: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # A decode launch's shared rows cover both ranks of a pair.
    return x.new_empty((rows, 8192)), x.new_empty((x.shape[0], 8192))


def routed_experts_with_pair_partials(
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
    x: torch.Tensor,
    shared_up: torch.Tensor,
    shared_down: torch.Tensor,
    partials: torch.Tensor,
) -> torch.Tensor:
    # The shared rows land in `partials` and the partner's workspace.
    return x.new_empty((rows, 8192))
