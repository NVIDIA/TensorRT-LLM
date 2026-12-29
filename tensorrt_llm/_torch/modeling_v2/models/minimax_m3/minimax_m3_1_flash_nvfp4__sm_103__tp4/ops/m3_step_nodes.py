# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compiles, outside capture, the family's step-graph row copies (`minimax_m3/ops/step_copy`: `rows_copy` and
`pdl_clone`) with the specializations this target's decode step graph uses."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.step_copy import pdl_clone, rows_copy


def warm_up(device: torch.device, hidden_size: int, capture_layers: int) -> None:
    """Compile every variant the step graph launches, outside capture."""
    with torch.cuda.device(device):
        buf = torch.zeros(
            16, max(capture_layers, 1) * hidden_size, dtype=torch.bfloat16, device=device
        )
        h = torch.zeros(8, hidden_size, dtype=torch.bfloat16, device=device)
        rows_copy(buf[:8, :hidden_size], h, pdl=False)
        rows_copy(buf[:8, :hidden_size], h, pdl=True)
        pdl_clone(h[:7])
        torch.cuda.synchronize(device)
