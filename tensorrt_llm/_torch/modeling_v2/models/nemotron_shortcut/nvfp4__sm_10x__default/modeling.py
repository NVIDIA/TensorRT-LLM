# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mixed-precision text-generation target for Blackwell and Rubin."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import is_blackwell_datacenter

from ..decoder import ShortcutDecoder, ShortcutForCausalLM, bind_projection
from ..ops.moe.nvfp4_fused_moe import _F32_MAX_RECIP_NORMAL, _F32_MIN_NORMAL
from .ops import Nvfp4Projection, fused_nvfp4_experts, grouped_quantized_experts
from .weights import load, plan_weights


class Nvfp4Decoder(ShortcutDecoder):
    def __init__(self, model_config: Any) -> None:
        self.uniform_expert_scales: dict[str, bool] = {}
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

    def _moe_views(self, prefix: str) -> dict:
        views = super()._moe_views(prefix)
        up, down = views["experts_up"], views["experts_down"]
        placement = views.get("placement")
        online_scales_uniform = (
            placement is None
            or not placement.online
            or (
                getattr(self, "uniform_expert_scales", {}).get(f"{prefix}experts_up", False)
                and getattr(self, "uniform_expert_scales", {}).get(f"{prefix}experts_down", False)
            )
        )
        if (
            IS_CUTLASS_DSL_AVAILABLE
            and is_blackwell_datacenter()
            and online_scales_uniform
            and isinstance(up, Nvfp4Projection)
            and isinstance(down, Nvfp4Projection)
            and up.weight.shape[0] > 0
            and up.weight.shape[1] == down.weight.shape[2] * 2
            and up.weight.shape[2] * 2 % 256 == 0
            and 0 < self.topk <= 22
            and self.moe_ep_size * up.weight.shape[0] <= 1024
            and _F32_MIN_NORMAL <= self.clamp <= _F32_MAX_RECIP_NORMAL
            and bool((up.inverse_input_scale == up.inverse_input_scale[0]).all())
            and bool((down.inverse_input_scale == down.inverse_input_scale[0]).all())
        ):
            views["expert_op"] = partial(
                fused_nvfp4_experts,
                num_slots=self.moe_ep_size * up.weight.shape[0],
                batch_invariant=self.batch_invariant
                or self.model_config.moe_disable_finalize_fusion,
            )
        return views

    _grouped_experts = staticmethod(grouped_quantized_experts)


class ShortcutNvfp4ForCausalLM(ShortcutForCausalLM):
    decoder_cls = Nvfp4Decoder
    weight_loader = staticmethod(load)
    supports_nvfp4_kv_cache = True
