# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 ModelCore weight bindings and dual-die HBM4 placement for Rubin SM107."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .._nvfp4_weights import Projection as _BaseProjection
from .._nvfp4_weights import load as _load_base
from .._nvfp4_weights import place_weights_die_alternating
from .._nvfp4_weights import plan_weights as _plan_base
from .ops import Fp8Projection, Nvfp4Projection


class _Sm107Projection(_BaseProjection):
    def view(self, w: Mapping[str, torch.Tensor]) -> Fp8Projection | Nvfp4Projection:  # type: ignore[override]
        return super().view(w, fp8_cls=Fp8Projection, nvfp4_cls=Nvfp4Projection)


def plan_weights(model_config: Any):
    manifest, shapes, projs = _plan_base(model_config)
    wrapped = {k: [_Sm107Projection(**vars(p)) for p in parts] for k, parts in projs.items()}
    return manifest, shapes, wrapped


def load(model: Any, weights: Mapping[str, Any]) -> None:
    _load_base(model, weights)
    place_weights_die_alternating(model)
