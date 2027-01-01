# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rubin (SM107) specialized FP8 and NVFP4 projection and MoE ops."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ..kernels.dense.act_quant import FP8_IN_GEMM_ROWS
from ..kernels.gemm.fp8_merged import MergedFp8Weights, pack_merged_fp8_weights
from ..kernels.rubin_tcgen05 import is_tcgen05_supported
from ..moe import clamped_relu2_q, grouped_quantized_experts, soft_clamped_relu2
from ..ops.gemm.fp8 import fp8_projection
from ..ops.gemm.fp8_merged_gemm import fp8_merged_gemm
from ..ops.gemm.fp8_preq import fp8_preq_projection
from ..ops.gemm.nvfp4 import nvfp4_fixed_cutlass_gemm, nvfp4_masked_gemm
from ..ops.gemm.nvfp4_low_m_gemm import build_activation_table as _build_nvfp4_activation_table
from ..ops.gemm.nvfp4_low_m_gemm import nvfp4_low_m_gemm
from ..ops.gemm.nvfp4_preq_low_m_gemm import nvfp4_preq_low_m_gemm
from ..ops.gemm.nvfp4_preq_relu2_quant_gemm import nvfp4_preq_relu2_quant_gemm
from ..ops.gemm.rubin_fp8 import FP8_LOW_M_ROWS, rubin_fp8_gemm, rubin_fp8_picked_gemm
from ..ops.gemm.rubin_nvfp4_gemm import rubin_nvfp4_gemm
from ..ops.moe.rubin_nvfp4_fused_moe import rubin_nvfp4_fused_moe
from ..ops.moe.rubin_nvfp4_fused_preq_moe import rubin_nvfp4_fused_preq_moe

__all__ = [
    "QuantPlan",
    "quant_plan",
    "Fp8Projection",
    "Nvfp4Projection",
    "MergedOutput",
    "make_merged_fp8_outputs",
    "fused_nvfp4_experts",
    "grouped_quantized_experts",
    "nvfp4_low_m_available",
    "warm_nvfp4_relu2_table",
]


@dataclass(frozen=True)
class QuantPlan:
    """Explicit producer-side quantization target passed without tensor attribute mutation."""

    kind: str  # "fp8" or "nvfp4"
    scale: torch.Tensor
    min_rows: int = 1

    def wants(self, rows: int) -> bool:
        return rows >= self.min_rows


def _unwrap_consumers(consumers: Sequence[Any]) -> list[Any]:
    parts: list[Any] = []
    for consumer in consumers:
        if consumer is None:
            continue
        kw = getattr(consumer, "keywords", None)
        if isinstance(kw, dict):
            if "weight" in kw:
                consumer = kw["weight"]
            elif "parts" in kw:
                parts.extend(_unwrap_consumers(kw["parts"]))
                continue
        if isinstance(consumer, MergedOutput):
            parts.extend(consumer.parts)
        elif isinstance(consumer, (list, tuple)):
            parts.extend(_unwrap_consumers(consumer))
        else:
            parts.append(consumer)
    return parts


def quant_plan(consumers: Sequence[Any], *, match_low_m: bool = False) -> QuantPlan | None:
    """Bind the producer threshold and the input format of the largest MMA bucket."""
    parts = _unwrap_consumers(consumers)
    if not parts:
        return None
    if all(isinstance(part, Fp8Projection) for part in parts):
        kind = "fp8"
        scales = [part.input_scale for part in parts]
        in_gemm = any(part.low_m for part in parts)
        total_n = sum(part.weight.shape[0] for part in parts)
        # Norm and attention can supply FP8 as soon as a standalone MMA stops quantizing inline.
        inline_rows = FP8_LOW_M_ROWS if match_low_m and len(parts) == 1 else FP8_IN_GEMM_ROWS
        min_rows = 1 if (not in_gemm or total_n >= 2048) else inline_rows + 1
    elif all(isinstance(part, Nvfp4Projection) and part.weight.dim() == 2 for part in parts):
        kind = "nvfp4"
        scales = [part.inverse_input_scale for part in parts]
        min_rows = 1
    else:
        return None
    if any(s.numel() != 1 or s.dtype != torch.float32 for s in scales):
        return None
    if not all(torch.equal(s, scales[0]) for s in scales[1:]):
        return None
    plan = QuantPlan(kind, scales[0].reshape(1), min_rows)
    if kind == "fp8":
        for part in parts:
            part.warmup_preq = plan.wants(FP8_LOW_M_ROWS)
    return plan


def nvfp4_low_m_available() -> bool:
    if not torch.cuda.is_available():
        return False
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    return IS_CUTLASS_DSL_AVAILABLE and is_tcgen05_supported()


_NVFP4_ACT_TABLES: dict[tuple[float, torch.device], torch.Tensor] = {}


def _cached_nvfp4_relu2_table(clamp: float, device: torch.device) -> torch.Tensor | None:
    key = (float(clamp), device)
    table = _NVFP4_ACT_TABLES.get(key)
    if table is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return None
        table = _build_nvfp4_activation_table(lambda v: soft_clamped_relu2(v, clamp), device)
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        _NVFP4_ACT_TABLES[key] = table
    return table


def warm_nvfp4_relu2_table(clamp: float, device: torch.device) -> torch.Tensor | None:
    return _cached_nvfp4_relu2_table(clamp, device)


@dataclass
class Fp8Projection:
    weight: torch.Tensor
    input_scale: torch.Tensor
    weight_scale: torch.Tensor
    low_m: bool = False
    deterministic: bool = False
    use_pdl: bool = True
    warmup_preq: bool = False

    def apply(self, x: torch.Tensor, *, quantized: torch.Tensor | None = None) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.weight.shape[0]))
        x = x.contiguous()
        if self.deterministic:
            if quantized is not None:
                return fp8_preq_projection(
                    quantized, self.weight, self.input_scale, self.weight_scale, out_dtype=x.dtype
                )
            return fp8_projection(x, self.weight, self.input_scale, self.weight_scale)
        return rubin_fp8_gemm(
            x,
            self.weight,
            self.input_scale,
            self.weight_scale,
            packed=quantized,
            low_m=self.low_m,
            use_pdl=self.use_pdl,
            warmup_preq=self.warmup_preq,
        )


class _MergedFp8State:
    __slots__ = ("packed", "pending", "split")

    def __init__(self, packed: MergedFp8Weights) -> None:
        self.packed = packed
        self.pending: tuple[torch.Tensor, torch.Tensor] | None = None
        self.split: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def ensure_picked_split_weights(self) -> bool:
        """Publish the two pairs together. A failed allocation leaves no partial state."""
        pk = self.packed
        if len(pk.segment_rows) != 5 or sum(pk.segment_rows[:3]) != pk.split_out:
            return False
        if self.split is None:
            w, sr, so = pk.weight, pk.scales_rel, pk.split_out
            qc, _, _, iqc, _ = pk.segment_rows
            self.split = (
                torch.cat((w[qc:so], w[so + iqc :])),
                torch.cat((sr[qc:so], sr[so + iqc :])),
                torch.cat((w[:qc], w[so : so + iqc])),
                torch.cat((sr[:qc], sr[so : so + iqc])),
            )
        return True


class MergedOutput:
    def __init__(self, state: _MergedFp8State, index: int, parts: Sequence[Fp8Projection]) -> None:
        self.state = state
        self.index = index
        self.parts = tuple(parts)

    def apply_picked_split(
        self,
        x: torch.Tensor,
        pick_rows: torch.Tensor,
        *,
        quantized: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        st = self.state
        assert st.split is not None
        return rubin_fp8_picked_gemm(x, pick_rows, st.packed, st.split, quantized)

    def apply(self, x: torch.Tensor, *, quantized: torch.Tensor | None = None) -> torch.Tensor:
        raw_x = x
        x_cont = x.contiguous()
        if self.index == 0:
            packed = self.state.packed
            result = fp8_merged_gemm(
                x_cont,
                packed.weight,
                packed.weight_scales,
                packed.input_scale,
                packed.ws0,
                packed.scales_rel,
                packed.split_out,
                packed.segment_rows,
                x_fp8=quantized,
            )
            self.state.pending = None if result is None else (raw_x, result[1])
            if result is not None:
                return result[0]
        else:
            pending, self.state.pending = self.state.pending, None
            if pending is not None and pending[0] is raw_x:
                return pending[1]
        return torch.cat([part.apply(x_cont, quantized=quantized) for part in self.parts], dim=-1)


def make_merged_fp8_outputs(
    qkv_parts: Sequence[Fp8Projection], idx_parts: Sequence[Fp8Projection]
) -> tuple[MergedOutput, MergedOutput]:
    split_out = sum(part.weight.shape[0] for part in qkv_parts)
    packed = pack_merged_fp8_weights(list(qkv_parts) + list(idx_parts), split_out)
    state = _MergedFp8State(packed)
    return MergedOutput(state, 0, qkv_parts), MergedOutput(state, 1, idx_parts)


@dataclass
class Nvfp4Projection:
    weight: torch.Tensor
    block_scales: torch.Tensor
    inverse_input_scale: torch.Tensor
    alpha: torch.Tensor
    out_features: int
    uniform_input_scale: bool = False
    low_m: bool = False
    high_m_preq: bool = False
    deterministic: bool = False
    fixed_cutlass: bool = False

    def apply(
        self,
        x: torch.Tensor | None,
        *,
        quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        relu2_clamp: float | None = None,
        plan: QuantPlan | None = None,
    ) -> Any:
        assert x is not None or quantized is not None
        rows = x.shape[0] if x is not None else quantized[0].shape[0]
        dev = x.device if x is not None else quantized[0].device
        out_dtype = x.dtype if x is not None else torch.bfloat16
        if rows == 0:
            empty = torch.empty((0, self.out_features), dtype=out_dtype, device=dev)
            return empty if relu2_clamp is None else (empty, None)
        if x is not None:
            x = x.contiguous()
        want_plan = plan is not None and plan.wants(rows)
        fuse_clamp = relu2_clamp if (relu2_clamp is not None and not want_plan) else None
        out = None
        if quantized is not None:
            packed, scales = quantized
            if self.low_m and out_dtype == torch.bfloat16:
                if (
                    relu2_clamp is not None
                    and want_plan
                    and plan.kind == "nvfp4"
                    and self.out_features == self.weight.shape[0]
                ):
                    res = nvfp4_preq_relu2_quant_gemm(
                        packed,
                        scales,
                        self.weight,
                        self.block_scales,
                        self.alpha,
                        plan.scale,
                        relu2_clamp,
                    )
                    if res is not None:
                        return None, res
                table = None
                if fuse_clamp is not None:
                    table = _cached_nvfp4_relu2_table(fuse_clamp, packed.device)
                if fuse_clamp is None or table is not None:
                    out = nvfp4_preq_low_m_gemm(
                        packed,
                        scales,
                        self.weight,
                        self.block_scales,
                        self.alpha,
                        table,
                        allow_high_m=self.high_m_preq,
                    )
        else:
            assert x is not None
            if self.low_m and out_dtype == torch.bfloat16 and x.data_ptr() % 16 == 0:
                table = None
                if fuse_clamp is not None:
                    table = _cached_nvfp4_relu2_table(fuse_clamp, dev)
                if fuse_clamp is None or table is not None:
                    out = nvfp4_low_m_gemm(
                        x,
                        self.weight,
                        self.block_scales,
                        self.inverse_input_scale,
                        self.alpha,
                        table,
                    )
            if out is None:
                packed, scales = fp4_quantize(x, self.inverse_input_scale, 16)
        fused = out is not None and fuse_clamp is not None
        if out is None:
            if self.fixed_cutlass:
                out = nvfp4_fixed_cutlass_gemm(
                    packed, self.weight, scales, self.block_scales, self.alpha, out_dtype
                )
            elif self.deterministic:
                out = nvfp4_gemm(
                    packed, self.weight, scales, self.block_scales, self.alpha, out_dtype
                )
            else:
                out = rubin_nvfp4_gemm(
                    packed, self.weight, scales, self.block_scales, self.alpha, out_dtype
                )
        out = out[:, : self.out_features]
        if relu2_clamp is None:
            return out
        if fused:
            return out, None
        return clamped_relu2_q(out, relu2_clamp, plan)

    def apply_experts(
        self, x: torch.Tensor, counts: torch.Tensor, start: int, end: int
    ) -> torch.Tensor:
        out = nvfp4_masked_gemm(
            x,
            counts,
            self.weight[start:end],
            self.block_scales[start:end],
            self.inverse_input_scale[start:end],
            self.alpha[start:end],
        )
        return out[..., : self.out_features]


def fused_nvfp4_experts(
    x: torch.Tensor | None,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Nvfp4Projection,
    down: Nvfp4Projection,
    ep_rank: int,
    clamp: float,
    *,
    num_slots: int,
    x_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
    batch_invariant: bool = False,
) -> torch.Tensor:
    """Let the Rubin dispatcher select Small-M or grouped GEMM for both input formats."""
    if batch_invariant:
        assert x_fp4 is None and x is not None
        return grouped_quantized_experts(x, expert_ids, scores, up, down, ep_rank, clamp)
    if x_fp4 is not None:
        x_q, x_sf = x_fp4
        return rubin_nvfp4_fused_preq_moe(
            x_q,
            x_sf,
            expert_ids,
            scores,
            up.weight,
            up.block_scales,
            up.alpha,
            down.weight,
            down.block_scales,
            down.inverse_input_scale,
            down.alpha,
            down.out_features,
            num_slots,
            ep_rank,
            clamp,
        )
    assert x is not None
    return rubin_nvfp4_fused_moe(
        x,
        expert_ids,
        scores,
        up.weight,
        up.block_scales,
        up.inverse_input_scale[:1],
        up.alpha,
        down.weight,
        down.block_scales,
        down.inverse_input_scale,
        down.alpha,
        down.out_features,
        num_slots,
        ep_rank,
        clamp,
    )
