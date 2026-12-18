# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded storage for eviction rounds."""

import torch


class CompressionBuffers:
    """Allocate resident rows and temporary score workspaces for an eviction round."""

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device

    def allocate(
        self,
        *shape: int,
        dtype: torch.dtype,
        rows_per_request: int = 1,
        fill: int | None = None,
    ) -> torch.Tensor:
        """Reserve independent rows for each request before compilation."""
        size = (self.capacity * rows_per_request, *shape)
        if fill is None:
            return torch.empty(size, dtype=dtype, device=self.device)
        return torch.full(size, fill, dtype=dtype, device=self.device)

    def batch_workspace(self, resident: torch.Tensor, count: int) -> torch.Tensor:
        """Keep the compiled single-request workspace intact during batch allocation."""
        if count > self.capacity:
            raise ValueError("Score workspace exceeds batch capacity")
        return torch.empty(resident.numel() * count, dtype=resident.dtype, device=self.device)
