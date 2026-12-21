# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight views for FP8 and NVFP4 projections; numeric contracts live in family ops."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ..kernels.dense.act_quant import FP8_IN_GEMM_ROWS, NVFP4_IN_GEMM_ROWS
from ..kernels.gemm.fp8_merged import MergedFp8Weights, pack_merged_fp8_weights
from ..kernels.moe.small_m_experts import small_m_supported
from ..moe import clamped_relu2_q, grouped_quantized_experts, soft_clamped_relu2
from ..ops.gemm.fp8 import fp8_projection
from ..ops.gemm.fp8_merged_gemm import fp8_merged_gemm
from ..ops.gemm.fp8_preq import fp8_preq_projection
from ..ops.gemm.nvfp4 import nvfp4_masked_gemm
from ..ops.gemm.nvfp4_fi_gemm import nvfp4_fi_gemm
from ..ops.gemm.nvfp4_low_m_gemm import build_activation_table as _build_nvfp4_activation_table
from ..ops.gemm.nvfp4_low_m_gemm import nvfp4_low_m_gemm
from ..ops.gemm.nvfp4_preq_low_m_gemm import nvfp4_preq_low_m_gemm
from ..ops.moe.nvfp4_fused_moe import nvfp4_fused_moe
from ..ops.moe.nvfp4_fused_preq_moe import nvfp4_fused_preq_moe
from ..ops.moe.small_m_nvfp4_moe import small_m_nvfp4_moe
from ..ops.moe.small_m_nvfp4_preq_moe import small_m_nvfp4_preq_moe

__all__ = [
    "QuantPlan",
    "quant_plan",
    "Fp8Projection",
    "Nvfp4Projection",
    "MergedOutput",
    "make_merged_fp8_outputs",
    "fused_nvfp4_experts",
    "grouped_experts",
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


def _has_merged_fp8(consumers: Sequence[Any]) -> bool:
    for consumer in consumers:
        if consumer is None:
            continue
        kw = getattr(consumer, "keywords", None)
        if isinstance(kw, dict):
            if "weight" in kw:
                consumer = kw["weight"]
            elif "parts" in kw:
                if _has_merged_fp8(kw["parts"]):
                    return True
                continue
        if isinstance(consumer, MergedOutput):
            return True
        if isinstance(consumer, (list, tuple)) and _has_merged_fp8(consumer):
            return True
    return False


def quant_plan(consumers: Sequence[Any]) -> QuantPlan | None:
    """Return a producer ``QuantPlan`` when all consumers share one format and input scale."""
    parts = _unwrap_consumers(consumers)
    if not parts:
        return None
    if all(isinstance(part, Fp8Projection) for part in parts):
        kind = "fp8"
        scales = [part.input_scale for part in parts]
        in_gemm = _has_merged_fp8(consumers)
        min_rows = FP8_IN_GEMM_ROWS + 1 if in_gemm else 1
    elif all(isinstance(part, Nvfp4Projection) and part.weight.dim() == 2 for part in parts):
        kind = "nvfp4"
        scales = [part.inverse_input_scale for part in parts]
        in_gemm = any(part.low_m for part in parts)
        min_rows = NVFP4_IN_GEMM_ROWS + 1 if in_gemm else 1
    else:
        return None
    if any(s.numel() != 1 or s.dtype != torch.float32 for s in scales):
        return None
    if not all(torch.equal(s, scales[0]) for s in scales[1:]):
        return None
    return QuantPlan(kind, scales[0].reshape(1), min_rows)


def nvfp4_low_m_available() -> bool:
    """Return whether the decode-row NVFP4 CuTe DSL kernel can run on the active device."""
    if not torch.cuda.is_available():
        return False
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    return IS_CUTLASS_DSL_AVAILABLE and torch.cuda.get_device_capability() in ((10, 0), (10, 3))


def _nvfp4_gemm_dispatch(
    packed: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_scales: torch.Tensor,
    alpha: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    deterministic: bool = False,
) -> torch.Tensor:
    if not deterministic:
        return nvfp4_fi_gemm(packed, weight, scales, block_scales, alpha, out_dtype)
    return nvfp4_gemm(packed, weight, scales, block_scales, alpha, out_dtype)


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
    """Pre-build and cache the BF16 clamped-ReLU2 lookup table before CUDA graph capture."""
    return _cached_nvfp4_relu2_table(clamp, device)


def _nvfp4_low_m(
    proj: Nvfp4Projection, x: torch.Tensor, relu2_clamp: float | None = None
) -> torch.Tensor | None:
    if x.dtype != torch.bfloat16 or x.data_ptr() % 16:
        return None
    table = None
    if relu2_clamp is not None:
        table = _cached_nvfp4_relu2_table(relu2_clamp, x.device)
        if table is None:
            return None
    return nvfp4_low_m_gemm(
        x, proj.weight, proj.block_scales, proj.inverse_input_scale, proj.alpha, table
    )


def _nvfp4_preq_low_m(
    proj: Nvfp4Projection,
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    relu2_clamp: float | None = None,
) -> torch.Tensor | None:
    table = None
    if relu2_clamp is not None:
        table = _cached_nvfp4_relu2_table(relu2_clamp, x_q.device)
        if table is None:
            return None
    return nvfp4_preq_low_m_gemm(
        x_q,
        x_sf,
        proj.weight,
        proj.block_scales,
        proj.alpha,
        table,
        allow_high_m=proj.high_m_preq,
    )


def grouped_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Nvfp4Projection,
    down: Nvfp4Projection,
    ep_rank: int,
    clamp: float,
    *,
    num_slots: int | None = None,
    x_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
    batch_invariant: bool = False,
) -> torch.Tensor:
    """Compute the rank's FP32 routed-expert partial via SmallM, fused NVFP4, or masked GEMM."""
    if num_slots is not None and up.uniform_input_scale and down.uniform_input_scale:
        return fused_nvfp4_experts(
            x,
            expert_ids,
            scores,
            up,
            down,
            ep_rank,
            clamp,
            num_slots=num_slots,
            x_fp4=x_fp4,
            batch_invariant=batch_invariant,
        )
    return grouped_quantized_experts(x, expert_ids, scores, up, down, ep_rank, clamp)


@dataclass
class Fp8Projection:
    weight: torch.Tensor
    input_scale: torch.Tensor
    weight_scale: torch.Tensor

    def apply(self, x: torch.Tensor, *, quantized: torch.Tensor | None = None) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.weight.shape[0]))
        if quantized is not None:
            return fp8_preq_projection(
                quantized, self.weight, self.input_scale, self.weight_scale, out_dtype=x.dtype
            )
        return fp8_projection(x.contiguous(), self.weight, self.input_scale, self.weight_scale)


class _MergedFp8State:
    __slots__ = ("packed", "pending")

    def __init__(self, packed: MergedFp8Weights) -> None:
        self.packed = packed
        self.pending: tuple[torch.Tensor, torch.Tensor] | None = None


class MergedOutput:
    """One output of a merged FP8 projection pair sharing one input tensor.

    Output 0 executes the merged FP8 OpWrapper and stashes output 1 keyed on the caller's
    original input tensor identity; any mismatch or unsupported shape falls back per part.
    """

    def __init__(self, state: _MergedFp8State, index: int, parts: Sequence[Fp8Projection]) -> None:
        self.state = state
        self.index = index
        self.parts = tuple(parts)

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
    """Pack FP8 QKV and index projections into one concatenated weight and return both views."""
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

    def apply(
        self,
        x: torch.Tensor,
        *,
        quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        relu2_clamp: float | None = None,
        plan: QuantPlan | None = None,
    ) -> Any:
        if x.shape[0] == 0:
            empty = x.new_empty((0, self.out_features))
            return empty if relu2_clamp is None else (empty, None)
        x = x.contiguous()
        want_plan = plan is not None and plan.wants(x.shape[0])
        if quantized is not None:
            packed, scales = quantized
            if self.low_m and x.dtype == torch.bfloat16:
                fuse_clamp = relu2_clamp if (relu2_clamp is not None and not want_plan) else None
                out = _nvfp4_preq_low_m(self, packed, scales, fuse_clamp)
                if out is not None:
                    out = out[:, : self.out_features]
                    if relu2_clamp is None:
                        return out
                    if fuse_clamp is not None:
                        return out, None
                    return clamped_relu2_q(out, relu2_clamp, plan)
        else:
            if self.low_m:
                fuse_clamp = relu2_clamp if (relu2_clamp is not None and not want_plan) else None
                out = _nvfp4_low_m(self, x, fuse_clamp)
                if out is not None:
                    out = out[:, : self.out_features]
                    if relu2_clamp is None:
                        return out
                    if fuse_clamp is not None:
                        return out, None
                    return clamped_relu2_q(out, relu2_clamp, plan)
            packed, scales = fp4_quantize(x, self.inverse_input_scale, 16)
        out = _nvfp4_gemm_dispatch(
            packed,
            self.weight,
            scales,
            self.block_scales,
            self.alpha,
            x.dtype,
            deterministic=self.deterministic,
        )
        out = out[:, : self.out_features]
        if relu2_clamp is None:
            return out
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
    """Run Blackwell NVFP4 routed experts via SmallM, fused NVFP4, or masked GEMM."""
    m_rows = expert_ids.shape[0]
    hidden = up.weight.shape[2] * 2
    use_small_m = not batch_invariant and small_m_supported(
        m_rows,
        expert_ids.shape[1],
        hidden,
        up.weight,
        down.weight,
        down.inverse_input_scale[:1],
        up.alpha,
        down.alpha,
    )
    if x_fp4 is not None:
        x_q, x_sf = x_fp4
        if use_small_m:
            return small_m_nvfp4_preq_moe(
                x_q,
                x_sf,
                expert_ids,
                scores,
                up.weight,
                up.block_scales,
                up.alpha,
                down.weight,
                down.block_scales,
                down.inverse_input_scale[:1],
                down.alpha,
                down.out_features,
                ep_rank,
                clamp,
            )
        return nvfp4_fused_preq_moe(
            x_q,
            x_sf,
            expert_ids,
            scores,
            up.weight,
            up.block_scales,
            up.alpha,
            down.weight,
            down.block_scales,
            down.inverse_input_scale[:1],
            down.alpha,
            down.out_features,
            num_slots,
            ep_rank,
            clamp,
            batch_invariant,
        )
    if use_small_m and x is not None:
        return small_m_nvfp4_moe(
            x,
            expert_ids,
            scores,
            up.weight,
            up.block_scales,
            up.inverse_input_scale[:1],
            up.alpha,
            down.weight,
            down.block_scales,
            down.inverse_input_scale[:1],
            down.alpha,
            down.out_features,
            ep_rank,
            clamp,
        )
    return nvfp4_fused_moe(
        x,
        expert_ids,
        scores,
        up.weight,
        up.block_scales,
        up.inverse_input_scale[:1],
        up.alpha,
        down.weight,
        down.block_scales,
        down.inverse_input_scale[:1],
        down.alpha,
        down.out_features,
        num_slots,
        ep_rank,
        clamp,
        batch_invariant,
        x_fp4=x_fp4,
    )
