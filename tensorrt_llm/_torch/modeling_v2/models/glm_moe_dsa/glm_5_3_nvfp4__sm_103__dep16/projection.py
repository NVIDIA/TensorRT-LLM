# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-local attention output projection for GLM-5.3 DEP16 on GB300."""

import torch
from torch import nn

_VALUE_WIDTH = 16384
_HIDDEN_SIZE = 6144


class Glm53Dep16OutputProjection(nn.Module):
    """Keep the unsharded BF16 matrix in the layout consumed by torch.mm."""

    def __init__(self, device: torch.device | str | None = None):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty((_VALUE_WIDTH, _HIDDEN_SIZE), device=device, dtype=torch.bfloat16),
            requires_grad=False,
        )

    @torch.no_grad()
    def load_weight(self, weight: torch.Tensor) -> None:
        if weight.shape != (_HIDDEN_SIZE, _VALUE_WIDTH) or weight.dtype != torch.bfloat16:
            raise ValueError(
                f"GLM-5.3 DEP16 o_proj requires a BF16 [{_HIDDEN_SIZE}, {_VALUE_WIDTH}] "
                f"checkpoint tensor, got {list(weight.shape)} {weight.dtype}"
            )
        self.weight.copy_(weight.t())

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.mm(values, self.weight)
