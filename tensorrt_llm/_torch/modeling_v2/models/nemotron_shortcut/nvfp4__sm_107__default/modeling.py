# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mixed-precision text-generation ModelCore for Rubin (SM107)."""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import partial
from typing import Any

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

from .. import archs
from ..decoder import ShortcutDecoder, ShortcutForCausalLM, bind_projection
from ..ops.moe.nvfp4_fused_moe import _F32_MAX_RECIP_NORMAL, _F32_MIN_NORMAL
from .ops import (
    Fp8Projection,
    MergedOutput,
    Nvfp4Projection,
    fused_nvfp4_experts,
    grouped_quantized_experts,
    make_merged_fp8_outputs,
    nvfp4_low_m_available,
    quant_plan,
    warm_nvfp4_relu2_table,
)
from .weights import load, plan_weights


class Nvfp4Sm107Decoder(ShortcutDecoder):
    def __init__(self, model_config: Any) -> None:
        self.uniform_expert_scales: dict[str, bool] = {}
        self.quant_config = model_config.quant_config
        self.nvfp4_kv = self.quant_config.quant_mode.has_fp4_kv_cache()
        self.weight_manifest, self.logical_shapes, self.projections = plan_weights(model_config)
        super().__init__(model_config)
        # Batch-invariant runs keep one kernel for every row count. Context-only
        # disaggregated servers run only prefills and skip decode-row autotuning.
        ctx_only = os.getenv("TRTLLM_DISAGG_ROLE") == "context"
        self.enable_pdl = get_env_enable_pdl()
        self.nvfp4_low_m = not self.batch_invariant and not ctx_only and nvfp4_low_m_available()
        self.merge_fp8_inputs = not self.batch_invariant and not ctx_only and self.tp_size <= 1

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
        parts = []
        for spec in self.projections[name]:
            part = spec.view(self.w, fp8_cls=Fp8Projection, nvfp4_cls=Nvfp4Projection)
            if isinstance(part, (Fp8Projection, Nvfp4Projection)) and part.weight.dim() == 2:
                # Independent K splits can round the same replicated output to different BF16 bits.
                replicated = spec.is_replicated_tp_part(self.tp_size, self.heads_kv_global)
                part.low_m = self.nvfp4_low_m and not replicated
                part.deterministic = self.batch_invariant or replicated
                if isinstance(part, Nvfp4Projection):
                    part.high_m_preq = part.low_m and "shared" not in name
                    part.fixed_cutlass = replicated
                else:
                    part.use_pdl = self.enable_pdl
            parts.append(part)
        view = parts[0] if len(parts) == 1 else parts
        return bind_projection(view) if len(self.logical_shapes[name]) == 2 else view

    def build_layer_views(self) -> None:
        super().build_layer_views()
        if self.nvfp4_low_m and self.w:
            dev = next(iter(self.w.values())).device
            if dev.type == "cuda":
                warm_nvfp4_relu2_table(self.clamp, dev)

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
        self._merge_input_projections(views)
        return views

    def _merge_input_projections(self, views: dict[str, Any]) -> None:
        """Merge FP8 QKV and index projections when they share one input scale."""
        if not self.merge_fp8_inputs or self.tp_size > 1:
            return
        qkv_bound, idx_bound = views.get("qkv"), views.get("idx")
        qkv_parts = self._fp8_parts(qkv_bound)
        idx_parts = self._fp8_parts(idx_bound)
        if not qkv_parts or not idx_parts:
            return
        parts = qkv_parts + idx_parts
        scale = parts[0].input_scale
        if not all(torch.equal(part.input_scale, scale) for part in parts[1:]):
            return
        merged_qkv, merged_idx = make_merged_fp8_outputs(qkv_parts, idx_parts)
        views["qkv"] = bind_projection(merged_qkv)
        views["idx"] = bind_projection(merged_idx)

    @staticmethod
    def _fp8_parts(bound: Any) -> list[Fp8Projection] | None:
        kw = getattr(bound, "keywords", None)
        if not isinstance(kw, dict):
            return None
        if "parts" in kw:
            out: list[Fp8Projection] = []
            for p in kw["parts"]:
                pkw = getattr(p, "keywords", None)
                w = pkw.get("weight") if isinstance(pkw, dict) else None
                if not isinstance(w, Fp8Projection):
                    return None
                out.append(w)
            return out
        w = kw.get("weight")
        return [w] if isinstance(w, Fp8Projection) else None

    def _mlp(
        self,
        x: torch.Tensor,
        up: Any,
        down: Any,
        tp_reduce: Callable[[torch.Tensor], torch.Tensor],
        layer: int | None = None,
        lora_params: Any = None,
        *,
        x_q: Any = None,
        plan_down: Any = None,
    ) -> torch.Tensor:
        up_kw = getattr(up, "keywords", None)
        up_weight = up_kw.get("weight") if isinstance(up_kw, dict) else up
        if (
            self.nvfp4_low_m
            and not lora_params
            and isinstance(up_weight, Nvfp4Projection)
            and up_weight.low_m
        ):
            h, h_q = up_weight.apply(x, quantized=x_q, relu2_clamp=self.clamp, plan=plan_down)
            return tp_reduce(self._adapted_mm(h, down, "down", layer, lora_params, quantized=h_q))
        return super()._mlp(
            x,
            up,
            down,
            tp_reduce,
            layer,
            lora_params,
            x_q=x_q,
            plan_down=plan_down,
        )

    def _quant_plan(self, *consumers: Any, match_low_m: bool = False) -> Any:
        # Batch-invariant runs keep the separate quantizers at their fixed launch shapes.
        return None if self.batch_invariant else quant_plan(consumers, match_low_m=match_low_m)

    def _moe_views(self, prefix: str) -> dict[str, Any]:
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
            and archs.is_sm10x()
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
            det_moe = self.batch_invariant or self.model_config.moe_disable_finalize_fusion
            if det_moe:
                views["use_nvfp4_ag"] = False
            views["expert_op"] = partial(
                fused_nvfp4_experts,
                num_slots=self.moe_ep_size * up.weight.shape[0],
                batch_invariant=det_moe,
            )
        else:
            views["use_nvfp4_ag"] = False
            if not isinstance(up, torch.Tensor):
                views["expert_op"] = grouped_quantized_experts
        return views

    _grouped_experts = staticmethod(grouped_quantized_experts)


class ShortcutNvfp4Sm107ForCausalLM(ShortcutForCausalLM):
    decoder_cls = Nvfp4Sm107Decoder
    weight_loader = staticmethod(load)
    supports_nvfp4_kv_cache = True

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        # Reserve draft-only copies before the engine sizes the KV cache.
        core = self.model
        if not (self.draft_model is not None and core.merge_fp8_inputs and core.mtp_pick_attention):
            return
        qkv = core.mtp["qkv"].keywords.get("weight")
        if isinstance(qkv, MergedOutput):
            try:
                if qkv.state.ensure_picked_split_weights():
                    core.mtp["picked_split"] = qkv.apply_picked_split
            except torch.cuda.OutOfMemoryError:
                logger.warning("Insufficient memory for split draft weights. Use full projections.")
