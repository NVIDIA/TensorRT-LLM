# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 ModelCore weight bindings for Blackwell SM100/SM103."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .._nvfp4_weights import Projection as _BaseProjection
from .._nvfp4_weights import load as load
from .._nvfp4_weights import plan_weights as _plan_base
from .ops import Fp8Projection, Nvfp4Projection


class _Sm10xProjection(_BaseProjection):
    def view(self, w: Mapping[str, torch.Tensor]) -> Fp8Projection | Nvfp4Projection:  # type: ignore[override]
        return super().view(w, fp8_cls=Fp8Projection, nvfp4_cls=Nvfp4Projection)


def plan_weights(model_config: Any):
    manifest, shapes, projs = _plan_base(model_config)
    wrapped = {k: [_Sm10xProjection(**vars(p)) for p in parts] for k, parts in projs.items()}
    return manifest, shapes, wrapped
