# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mixed-precision text-generation target for Blackwell."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ..decoder import ShortcutDecoder, ShortcutForCausalLM, bind_projection
from .ops import grouped_quantized_experts
from .weights import load, plan_weights


class Nvfp4Decoder(ShortcutDecoder):
    def __init__(self, model_config: Any) -> None:
        self.quant_config = model_config.quant_config
        self.nvfp4_kv = self.quant_config.quant_mode.has_fp4_kv_cache()
        self.weight_manifest, self.logical_shapes, self.projections = plan_weights(model_config)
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
        parts = self.projections.get(name)
        if not parts:
            super()._declare_matrix(weights, name, shape, P)
            return
        for part in parts:
            part.declare(weights, P)

    def slot_weights(self, prefix: str) -> dict[str, torch.nn.Parameter]:
        slots: dict[str, torch.nn.Parameter] = {}
        for plane in ("up", "down"):
            name = f"{prefix}experts_{plane}"
            slots[plane] = self.w[name]
            parts = self.projections.get(name)
            if parts and parts[0].algorithm == "NVFP4":
                slots[f"{plane}_weight_scale"] = self.w[f"{name}_weight_scale"]
                slots[f"{plane}_inv_input_scale"] = self.w[f"{name}_inv_input_scale"]
                slots[f"{plane}_alpha"] = self.w[f"{name}_alpha"]
        return slots

    def _matrix_view(self, name: str) -> Any:
        if name not in self.projections:
            return super()._matrix_view(name)
        parts = [part.view(self.w) for part in self.projections[name]]
        view = parts[0] if len(parts) == 1 else parts
        return bind_projection(view) if len(self.logical_shapes[name]) == 2 else view

    def _declare_attention(
        self,
        w: dict[str, torch.nn.Parameter],
        prefix: str,
        P: Callable[..., torch.nn.Parameter],
    ) -> None:
        super()._declare_attention(w, prefix, P)
        if self.nvfp4_kv:
            w[prefix + "kv_scales"] = P(3, dtype=torch.float32)
            w[prefix + "inv_kv_scales"] = P(3, dtype=torch.float32)

    def _attention_views(self, prefix: str) -> dict[str, Any]:
        views = super()._attention_views(prefix)
        if self.nvfp4_kv:
            views["kv_scales"] = self.w[prefix + "kv_scales"]
            views["inv_kv_scales"] = self.w[prefix + "inv_kv_scales"]
        return views

    _grouped_experts = staticmethod(grouped_quantized_experts)


class ShortcutNvfp4ForCausalLM(ShortcutForCausalLM):
    decoder_cls = Nvfp4Decoder
    weight_loader = staticmethod(load)
