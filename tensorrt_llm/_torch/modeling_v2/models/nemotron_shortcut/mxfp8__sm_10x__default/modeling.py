# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text generation with block-scaled E4M3 projections and expert banks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ..decoder import ShortcutDecoder, ShortcutForCausalLM, bind_projection
from ..moe import grouped_quantized_experts
from .ops import Mxfp8Projection
from .weights import load, plan_weights


class Mxfp8Decoder(ShortcutDecoder):
    def __init__(self, model_config: Any) -> None:
        self.quant_config = model_config.quant_config
        self.weight_manifest, self.logical_shapes, self.mxfp8_shapes = plan_weights(model_config)
        super().__init__(model_config)

    def _declare_matrix(
        self,
        weights: dict[str, torch.nn.Parameter],
        name: str,
        shape: tuple[int, ...],
        P: Callable[..., torch.nn.Parameter],
    ) -> None:
        if shape != self.logical_shapes[name]:
            raise ValueError(f"{name}: declared shape {shape} differs from the weight plan")
        if name not in self.mxfp8_shapes:
            super()._declare_matrix(weights, name, shape, P)
            return
        *bank, rows, cols = shape
        padded_n, padded_k = (rows + 127) // 128 * 128, (cols + 127) // 128 * 128
        weights[name] = P(*bank, padded_n, padded_k, dtype=torch.float8_e4m3fn)
        weights[name + "_scale"] = P(*bank, padded_n * (padded_k // 32), dtype=torch.uint8)

    def slot_weights(self, prefix: str) -> dict[str, torch.nn.Parameter]:
        slots: dict[str, torch.nn.Parameter] = {}
        for plane in ("up", "down"):
            name = f"{prefix}experts_{plane}"
            slots[plane] = self.w[name]
            if name in self.mxfp8_shapes:
                slots[f"{plane}_scale"] = self.w[f"{name}_scale"]
        return slots

    def _matrix_view(self, name: str) -> Any:
        if name in self.mxfp8_shapes:
            view = Mxfp8Projection(
                self.w[name], self.w[name + "_scale"], self.mxfp8_shapes[name][0]
            )
            return bind_projection(view) if len(self.logical_shapes[name]) == 2 else view
        return super()._matrix_view(name)

    _grouped_experts = staticmethod(grouped_quantized_experts)


class ShortcutMxfp8ForCausalLM(ShortcutForCausalLM):
    decoder_cls = Mxfp8Decoder
    weight_loader = staticmethod(load)
