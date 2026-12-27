# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The warm-up of this target's step-graph copy kernels (the family's `ops/step_copy`).

The decode step graph runs `rows_copy` with PDL and early release (the layer captures into the DSpark capture
buffer) and `pdl_clone` (the drafter's first-layer residual); `warm_up` compiles both outside capture.
"""

from __future__ import annotations

import torch

from ...ops.step_copy import pdl_clone, rows_copy


def warm_up(device: torch.device, hidden_size: int, capture_layers: int) -> None:
    """Compile the copies outside capture, with the specializations the step graph uses (PDL with early release;
    `pdl_clone`'s PDL copy)."""
    with torch.cuda.device(device):
        buf = torch.zeros(
            16, max(capture_layers, 1) * hidden_size, dtype=torch.bfloat16, device=device
        )
        h = torch.zeros(8, hidden_size, dtype=torch.bfloat16, device=device)
        rows_copy(buf[:8, :hidden_size], h, pdl=True, early_release=True)
        pdl_clone(h[:7])
        torch.cuda.synchronize(device)
