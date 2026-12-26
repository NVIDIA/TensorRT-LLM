# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs for the DeepSeek V4.1 gate and fused routing kernel."""

import torch

# DeepSeek-V4.1 shape: 384 experts, hidden 5120, top-6, routed scaling 2.5.
NUM_EXPERTS = 384
HIDDEN_SIZE = 5120
TOP_K = 6
ROUTED_SCALING_FACTOR = 2.5


def _make_inputs(
    num_tokens: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(num_tokens, HIDDEN_SIZE, device="cuda", generator=gen) * 0.5).bfloat16()
    weight = (torch.randn(NUM_EXPERTS, HIDDEN_SIZE, device="cuda", generator=gen) * 0.1).bfloat16()
    bias = torch.randn(NUM_EXPERTS, device="cuda", generator=gen) * 0.25
    global_scale = torch.tensor([448.0 * 6.0 / 20.0], dtype=torch.float32, device="cuda")
    return x, weight, bias, global_scale
