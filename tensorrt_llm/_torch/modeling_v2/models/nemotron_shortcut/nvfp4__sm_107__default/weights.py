# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 ModelCore weight bindings and dual-die HBM4 placement for Rubin SM107."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .._nvfp4_weights import load as _load_base
from .._nvfp4_weights import plan_weights as plan_weights
from ..kernels.rubin_tcgen05 import (
    die_alternating_place,
    rubin_die_locality_enabled,
    sm_die_info_tensor,
)


@torch.no_grad()
def load(model: Any, weights: Mapping[str, Any]) -> None:
    """Load the checkpoint, then place static NVFP4 expert banks on alternating dies."""
    _load_base(model, weights)
    core = model.model
    if not core.w:
        return
    dev = next(iter(core.w.values())).device
    if dev.type != "cuda" or not rubin_die_locality_enabled(dev):
        return
    sm_die_info_tensor(dev)
    for parts in core.projections.values():
        for part in parts:
            if not part.is_bank or part.algorithm != "NVFP4":
                continue
            prefix = part.name.removesuffix("experts_up").removesuffix("experts_down")
            eplb = core.expert_placements.get(prefix)
            if eplb is not None and eplb.online:
                continue
            param = core.w[part.name]
            if param.is_cuda:
                param.data = die_alternating_place(param.data)
    torch.cuda.current_stream(dev).synchronize()
