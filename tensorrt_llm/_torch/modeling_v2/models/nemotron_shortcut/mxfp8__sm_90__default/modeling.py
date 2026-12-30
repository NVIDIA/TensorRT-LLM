# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 (W8A16) text-generation target for Hopper (SM90)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from .. import archs
from ..decoder import ShortcutSm90ForCausalLM, Sm90ShortcutDecoder, bind_projection
from .ops import Mxfp8W8A16Projection, grouped_mxfp8_w8a16_experts
from .weights import load, plan_weights


class Mxfp8Sm90Decoder(Sm90ShortcutDecoder):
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
        # Store linear E4M3 weights and linear UE8M0 scales without 128x4 swizzle padding.
        weights[name] = P(*bank, rows, cols, dtype=torch.float8_e4m3fn)
        weights[name + "_scale"] = P(*bank, rows, cols // 32, dtype=torch.uint8)

    def _matrix_view(self, name: str) -> Any:
        if name in self.mxfp8_shapes:
            view = Mxfp8W8A16Projection(self.w[name], self.w[name + "_scale"])
            return bind_projection(view) if len(self.logical_shapes[name]) == 2 else view
        return super()._matrix_view(name)

    _grouped_experts = staticmethod(grouped_mxfp8_w8a16_experts)


class ShortcutMxfp8Sm90ForCausalLM(ShortcutSm90ForCausalLM):
    decoder_cls = Mxfp8Sm90Decoder
    weight_loader = staticmethod(load)

    @classmethod
    def get_model_defaults(cls, llm_args: Any) -> dict[str, Any]:
        defaults = super().get_model_defaults(llm_args)
        if (
            getattr(llm_args, "enable_attention_dp", False)
            and getattr(llm_args, "tensor_parallel_size", 1) >= 8
            and (mem_gib := archs.device_memory_gib()) is not None
            and mem_gib < archs.MIN_SM90_FULL_LAYOUT_GIB
        ):
            # Replicated non-routed weights leave narrow HBM headroom on SM90 DP8 GPUs under 100 GiB.
            defaults["cuda_graph_config"] = None
        return defaults
