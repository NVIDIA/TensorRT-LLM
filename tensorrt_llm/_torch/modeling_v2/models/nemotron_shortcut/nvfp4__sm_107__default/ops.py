# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from ..kernels.gemm.fp8_merged import (
    MergedFp8Weights,
    _cublas_rescale_split,
    pack_merged_fp8_weights,
)
from ..kernels.moe.small_m_experts import small_m_supported
from ..kernels.rubin_tcgen05 import (
    cublas_scaled_mm_sm107,
    is_tcgen05_supported,
    torch_scaled_mm_sm107,
    tuned_fp8_gemm_sm107,
)
from ..moe import clamped_relu2_q, grouped_quantized_experts, soft_clamped_relu2
from ..ops.gemm.fp8 import fp8_projection
from ..ops.gemm.fp8_merged_gemm import fp8_merged_gemm
from ..ops.gemm.fp8_preq import fp8_preq_projection
from ..ops.gemm.nvfp4 import nvfp4_fixed_cutlass_gemm, nvfp4_masked_gemm
from ..ops.gemm.nvfp4_low_m_gemm import build_activation_table as _build_nvfp4_activation_table
from ..ops.gemm.nvfp4_low_m_gemm import nvfp4_low_m_gemm
from ..ops.gemm.nvfp4_preq_low_m_gemm import nvfp4_preq_low_m_gemm
from ..ops.gemm.nvfp4_preq_relu2_quant_gemm import nvfp4_preq_relu2_quant_gemm
from ..ops.gemm.rubin_nvfp4_gemm import rubin_nvfp4_gemm
from ..ops.moe.rubin_nvfp4_fused_moe import rubin_nvfp4_fused_moe
from ..ops.moe.rubin_nvfp4_fused_preq_moe import rubin_nvfp4_fused_preq_moe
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


def quant_plan(consumers: Sequence[Any]) -> QuantPlan | None:
    """Return a producer ``QuantPlan`` on SM107 (inline FP8 and NVFP4 quant from row 1)."""
    parts = _unwrap_consumers(consumers)
    if not parts:
        return None
    if all(isinstance(part, Fp8Projection) for part in parts):
        kind = "fp8"
        scales = [part.input_scale for part in parts]
        in_gemm = any(part.low_m for part in parts)
        total_n = sum(part.weight.shape[0] for part in parts)
        min_rows = 1 if (not in_gemm or total_n >= 2048) else FP8_IN_GEMM_ROWS + 1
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
    return QuantPlan(kind, scales[0].reshape(1), min_rows)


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


_SM107_FP8_MAX_M = 24
_SM107_FP8_MAX_N = 16384
_SM107_FP8_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24)
_SM107_FP8_OP = "trtllm::shortcut_sm107_fp8_low_m"
_SM107_FP8_PREQ_OP = "trtllm::shortcut_sm107_fp8_preq_low_m"
_SM107_FP8_FAILED: set[tuple[int, int, int, bool]] = set()
_SM107_FP8_TUNING_CACHE = None


def _sm107_fp8_bucket(rows: int) -> int:
    return next((b for b in _SM107_FP8_BUCKETS if b >= rows), -1)


def _get_sm107_fp8_tuning():
    global _SM107_FP8_TUNING_CACHE
    if _SM107_FP8_TUNING_CACHE is not None:
        return _SM107_FP8_TUNING_CACHE
    from tensorrt_llm._torch.autotuner import (
        ConstraintSpec,
        DistributedTuningStrategy,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    class Sm107Fp8MmaRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_mma",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            x, weight = inputs[0], inputs[1]
            m, k = x.shape
            n = weight.shape[0]
            return [
                t
                for t in warp_mma.candidate_tactics(m, n, k, True)
                if warp_mma.tactic_fits(n, k, t, m=m)
            ]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale = inputs[:4]
            return warp_mma.low_m_mma_gemm(
                x16=x,
                w_fp8=weight,
                weight_scale=weight_scale,
                input_scale=input_scale,
                fp8_act="quant",
                out_dtype=x.dtype,
                tactic=None if tactic == -1 else tactic,
            )

    class Sm107Fp8CublasRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_cublas",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale = inputs
            packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, input_scale)
            return cublas_scaled_mm_sm107(packed, weight, input_scale, weight_scale, x.dtype)

    class Sm107Fp8TorchMmRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_torch_mm",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale = inputs
            packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, input_scale)
            return torch_scaled_mm_sm107(packed, weight, input_scale, weight_scale, x.dtype)

    class Sm107Fp8PreqCublasRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_preq_cublas",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale, packed = inputs
            return cublas_scaled_mm_sm107(packed, weight, input_scale, weight_scale, x.dtype)

    class Sm107Fp8PreqTorchMmRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_preq_torch_mm",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale, packed = inputs
            return torch_scaled_mm_sm107(packed, weight, input_scale, weight_scale, x.dtype)

    class Sm107Fp8PreqMmaRunner(Sm107Fp8MmaRunner):
        def unique_id(self):
            return ("shortcut_sm107_fp8_preq_mma",)

    spec = (
        DynamicTensorSpec(
            input_idx=0,
            dim_idx=0,
            gen_tuning_buckets=_SM107_FP8_BUCKETS,
            map_to_tuning_buckets=_sm107_fp8_bucket,
        ),
    )
    cfg = TuningConfig(
        dynamic_tensor_specs=spec,
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    pcfg = TuningConfig(
        dynamic_tensor_specs=spec,
        constraint_specs=(ConstraintSpec(4, 0, lambda shapes: shapes[0][0]),),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    _SM107_FP8_TUNING_CACHE = (
        Sm107Fp8MmaRunner(),
        Sm107Fp8CublasRunner(),
        Sm107Fp8TorchMmRunner(),
        cfg,
        Sm107Fp8PreqMmaRunner(),
        Sm107Fp8PreqCublasRunner(),
        Sm107Fp8PreqTorchMmRunner(),
        pcfg,
    )
    return _SM107_FP8_TUNING_CACHE


def _tuned_sm107_fp8_low_m(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    packed: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if x.dtype != torch.bfloat16:
        return None
    rows, k = x.shape
    n = weight.shape[0]
    if n > _SM107_FP8_MAX_N or n % 8 != 0 or k % 64 != 0:
        return None
    from tensorrt_llm._torch.autotuner import AutoTuner

    tuner = AutoTuner.get()
    is_preq = packed is not None
    if rows > _SM107_FP8_MAX_M and tuner.is_tuning_mode and not tuner.skip_dynamic_tuning_buckets:
        try:
            mma_r, cub_r, th_r, cfg, pmma_r, pcub_r, pth_r, pcfg = _get_sm107_fp8_tuning()
            if is_preq:
                tuner.choose_one(
                    _SM107_FP8_PREQ_OP,
                    [pmma_r, pcub_r, pth_r],
                    pcfg,
                    [
                        x[:_SM107_FP8_MAX_M].contiguous(),
                        weight,
                        weight_scale,
                        input_scale,
                        packed[:_SM107_FP8_MAX_M].contiguous(),
                    ],
                )
            else:
                tuner.choose_one(
                    _SM107_FP8_OP,
                    [mma_r, cub_r, th_r],
                    cfg,
                    [x[:_SM107_FP8_MAX_M].contiguous(), weight, weight_scale, input_scale],
                )
        except Exception:  # noqa: BLE001
            pass
        return None
    if rows > _SM107_FP8_MAX_M:
        return None
    fail_key = (n, k, _sm107_fp8_bucket(rows), is_preq)
    if fail_key in _SM107_FP8_FAILED:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    try:
        mma_r, cub_r, th_r, cfg, pmma_r, pcub_r, pth_r, pcfg = _get_sm107_fp8_tuning()
        if is_preq:
            inputs = [x, weight, weight_scale, input_scale, packed]
            runner, tactic = tuner.choose_one(
                _SM107_FP8_PREQ_OP, [pmma_r, pcub_r, pth_r], pcfg, inputs
            )
            if runner in (pcub_r, pth_r):
                return runner(inputs, tactic=tactic)
            return None if (capturing and tactic == -1) else pmma_r(inputs, tactic=tactic)
        inputs = [x, weight, weight_scale, input_scale]
        runner, tactic = tuner.choose_one(_SM107_FP8_OP, [mma_r, cub_r, th_r], cfg, inputs)
        if runner in (cub_r, th_r):
            return runner(inputs, tactic=tactic)
        return None if (capturing and tactic == -1) else mma_r(inputs, tactic=tactic)
    except Exception:  # noqa: BLE001
        if capturing:
            raise
        _SM107_FP8_FAILED.add(fail_key)
        return None


@dataclass
class Fp8Projection:
    weight: torch.Tensor
    input_scale: torch.Tensor
    weight_scale: torch.Tensor
    low_m: bool = False
    high_m_preq: bool = False
    deterministic: bool = False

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
        if self.low_m:
            sm107_out = _tuned_sm107_fp8_low_m(
                x, self.weight, self.weight_scale, self.input_scale, packed=quantized
            )
            if sm107_out is not None:
                return sm107_out
        packed = (
            quantized
            if quantized is not None
            else torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, self.input_scale)[0]
        )
        return tuned_fp8_gemm_sm107(
            packed, self.weight, self.input_scale, self.weight_scale, x.dtype
        )


class _MergedFp8State:
    __slots__ = (
        "packed",
        "pending",
        "kv_cols",
        "q_cols",
        "iq_cols",
        "kv_ik_weight",
        "kv_ik_scales_rel",
        "q_iq_weight",
        "q_iq_scales_rel",
    )

    def __init__(
        self,
        packed: MergedFp8Weights,
        qkv_parts: Sequence[Fp8Projection],
        idx_parts: Sequence[Fp8Projection],
    ) -> None:
        self.packed = packed
        self.pending: tuple[torch.Tensor, torch.Tensor] | None = None
        if len(qkv_parts) == 3 and len(idx_parts) == 2:
            self.q_cols = qkv_parts[0].weight.shape[0]
            self.kv_cols = packed.split_out - self.q_cols
            self.iq_cols = idx_parts[0].weight.shape[0]
        else:
            self.q_cols = self.kv_cols = self.iq_cols = 0
        self.kv_ik_weight: torch.Tensor | None = None
        self.kv_ik_scales_rel: torch.Tensor | None = None
        self.q_iq_weight: torch.Tensor | None = None
        self.q_iq_scales_rel: torch.Tensor | None = None

    def ensure_picked_split_weights(self) -> bool:
        if self.q_cols == 0:
            return False
        if self.kv_ik_weight is None:
            w = self.packed.weight
            sr = self.packed.scales_rel
            so = self.packed.split_out
            qc, iqc = self.q_cols, self.iq_cols
            self.kv_ik_weight = torch.cat((w[qc:so], w[so + iqc :]), dim=0).contiguous()
            self.kv_ik_scales_rel = torch.cat((sr[qc:so], sr[so + iqc :]), dim=0).contiguous()
            self.q_iq_weight = torch.cat((w[:qc], w[so : so + iqc]), dim=0).contiguous()
            self.q_iq_scales_rel = torch.cat((sr[:qc], sr[so : so + iqc]), dim=0).contiguous()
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        st = self.state
        if not st.ensure_picked_split_weights():
            return None
        x_c = x.contiguous()
        pk = st.packed
        packed_in = (
            quantized
            if quantized is not None
            else torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x_c, pk.input_scale)[0]
        )
        kv_cat, ik = _cublas_rescale_split(
            packed_in,
            st.kv_ik_weight,
            pk.input_scale,
            pk.ws0,
            st.kv_ik_scales_rel,
            st.kv_cols,
            x_c.dtype,
        )
        m_pick = int(pick_rows.numel())
        if m_pick > 0:
            p_pick = packed_in.index_select(0, pick_rows)
            q_pick, iq_pick = _cublas_rescale_split(
                p_pick,
                st.q_iq_weight,
                pk.input_scale,
                pk.ws0,
                st.q_iq_scales_rel,
                st.q_cols,
                x_c.dtype,
            )
        else:
            q_pick = x_c.new_empty((0, st.q_cols))
            iq_pick = x_c.new_empty((0, st.iq_cols))
        return kv_cat, q_pick, iq_pick, ik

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
    state = _MergedFp8State(packed, qkv_parts, idx_parts)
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
    """Run Rubin SM107 NVFP4 routed experts via SmallM (<=512 rows) or M-major tcgen05 fused MoE."""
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
        if not batch_invariant:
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
    if use_small_m:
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
    if not batch_invariant:
        return rubin_nvfp4_fused_moe(
            x,
            expert_ids,
            scores,
            up.weight,
            up.block_scales,
            up.inverse_input_scale,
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
    assert x_fp4 is None and x is not None
    return grouped_quantized_experts(x, expert_ids, scores, up, down, ep_rank, clamp)
