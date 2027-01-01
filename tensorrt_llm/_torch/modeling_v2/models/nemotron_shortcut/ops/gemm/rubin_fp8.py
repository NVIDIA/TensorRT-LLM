# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Calibrated Rubin projections for BF16 and producer-quantized inputs."""

from __future__ import annotations

from functools import lru_cache

import torch

from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    ConstraintSpec,
    DistributedTuningStrategy,
    DynamicTensorSpec,
    TunableRunner,
    TuningConfig,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

from ...kernels.gemm.fp8_merged import MergedFp8Weights, _cublas_rescale_split
from ...kernels.rubin_tcgen05 import (
    cublas_scaled_mm_sm107,
    torch_scaled_mm_sm107,
    tuned_fp8_gemm_sm107,
)
from .fp8_merged_gemm import _fp8_merged_ref
from .fp8_preq import cublas_fp8_aligned

FP8_LOW_M_ROWS = 24
_SM107_FP8_MAX_N = 16384
_SM107_FP8_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, FP8_LOW_M_ROWS)
_SM107_FP8_OP = "trtllm::shortcut_sm107_fp8_low_m"
_SM107_FP8_PREQ_OP = "trtllm::shortcut_sm107_fp8_preq_low_m"


def _sm107_fp8_bucket(rows: int) -> int:
    return next((b for b in _SM107_FP8_BUCKETS if b >= rows), -1)


@lru_cache(maxsize=1024)
def _mma_tactics(m: int, n: int, k: int) -> tuple[warp_mma.Tactic, ...]:
    """Cache shape eligibility, never the outcome of a launch."""
    return tuple(
        t for t in warp_mma.candidate_tactics(m, n, k, True) if warp_mma.tactic_fits(n, k, t, m=m)
    )


@lru_cache(maxsize=2)
def _get_sm107_fp8_tuning(use_pdl: bool) -> tuple:
    class Sm107Fp8MmaRunner(TunableRunner):
        def __init__(self, runner_id: str) -> None:
            self._runner_id = runner_id

        def unique_id(self):
            return (self._runner_id,) if use_pdl else (self._runner_id, "no_pdl")

        def get_valid_tactics(self, inputs, profile, **kwargs):
            x, weight = inputs[0], inputs[1]
            m, k = x.shape
            n = weight.shape[0]
            return list(_mma_tactics(m, n, k))

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, input_scale = inputs[:4]
            packed = inputs[4] if len(inputs) == 5 else None
            return warp_mma.low_m_mma_gemm(
                x16=x if packed is None else None,
                x8=packed,
                w_fp8=weight,
                weight_scale=weight_scale,
                input_scale=input_scale,
                out_dtype=x.dtype,
                tactic=None if tactic == -1 else tactic,
                use_pdl=use_pdl,
            )

    class Sm107Fp8ScaledMmRunner(TunableRunner):
        def __init__(self, runner_id: str, gemm_fn, *, is_preq: bool) -> None:
            self._runner_id = runner_id
            self._gemm_fn = gemm_fn
            self._is_preq = is_preq

        def unique_id(self):
            return (self._runner_id,)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            if self._is_preq:
                x, weight, weight_scale, input_scale, packed = inputs
            else:
                x, weight, weight_scale, input_scale = inputs
                packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, input_scale)
            return self._gemm_fn(packed, weight, input_scale, weight_scale, x.dtype)

    spec = (
        DynamicTensorSpec(
            input_idx=0,
            dim_idx=0,
            gen_tuning_buckets=_SM107_FP8_BUCKETS,
            map_to_tuning_buckets=_sm107_fp8_bucket,
        ),
    )

    def _bundle(op_name: str, prefix: str, *, is_preq: bool):
        mma_r = Sm107Fp8MmaRunner(f"{prefix}_mma")
        cub_r = Sm107Fp8ScaledMmRunner(f"{prefix}_cublas", cublas_scaled_mm_sm107, is_preq=is_preq)
        th_r = Sm107Fp8ScaledMmRunner(f"{prefix}_torch_mm", torch_scaled_mm_sm107, is_preq=is_preq)
        cfg = TuningConfig(
            dynamic_tensor_specs=spec,
            constraint_specs=(
                (ConstraintSpec(4, 0, lambda shapes: shapes[0][0]),) if is_preq else ()
            ),
            use_cold_l2_cache=True,
            use_cuda_graph=True,
            distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
        )
        return (op_name if use_pdl else op_name + "_no_pdl", [mma_r, cub_r, th_r], cfg)

    return (
        _bundle(_SM107_FP8_OP, "shortcut_sm107_fp8", is_preq=False),
        _bundle(_SM107_FP8_PREQ_OP, "shortcut_sm107_fp8_preq", is_preq=True),
    )


def _tuned_sm107_fp8_low_m(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    packed: torch.Tensor | None,
    use_pdl: bool,
    warmup_preq: bool,
) -> torch.Tensor | None:
    if x.dtype != torch.bfloat16:
        return None
    rows, k = x.shape
    n = weight.shape[0]
    if n > _SM107_FP8_MAX_N or n % 8 != 0 or k % 64 != 0:
        return None
    tuner = AutoTuner.get()
    warmup = rows > FP8_LOW_M_ROWS
    if warmup:
        if not tuner.is_tuning_mode or tuner.skip_dynamic_tuning_buckets:
            return None
        x = x[:FP8_LOW_M_ROWS]
        if packed is not None:
            packed = packed[:FP8_LOW_M_ROWS] if warmup_preq else None
    if not _mma_tactics(x.shape[0], n, k):
        return None
    bundles = _get_sm107_fp8_tuning(use_pdl)
    op_name, runners, cfg = bundles[packed is not None]
    aligned = cublas_fp8_aligned(n, k)
    if not aligned:
        runners = runners[:1]
    inputs = [x, weight, weight_scale, input_scale]
    if packed is not None:
        inputs.append(packed)
    runner, tactic = tuner.choose_one(op_name, runners, cfg, inputs)
    if warmup:
        # Sparse attention can also return BF16 alone for the same output projection.
        if packed is not None:
            name, plain, config = bundles[0]
            tuner.choose_one(name, plain if aligned else plain[:1], config, inputs[:4])
        return None
    if (
        aligned
        and runner is runners[0]
        and tactic == -1
        and torch.cuda.is_current_stream_capturing()
    ):
        return None
    return runner(inputs, tactic=tactic)


class RubinFp8Gemm(OpWrapper):
    """Use one scalar calibration for both the inline and producer-quantized E4M3 paths."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(why="BF16 decode, MMA only", spec=dict(rows=1, n=72, preq=False)),
        Cell(why="producer quantization at the MMA limit", spec=dict(rows=24, n=128, preq=True)),
        Cell(why="producer quantization above the MMA limit", spec=dict(rows=25, n=128, preq=True)),
        Cell(
            why="ordinary prefill with a separate quantizer", spec=dict(rows=33, n=128, preq=False)
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        packed: torch.Tensor | None,
        low_m: bool,
        use_pdl: bool,
        warmup_preq: bool,
    ) -> torch.Tensor:
        if low_m:
            out = _tuned_sm107_fp8_low_m(
                x, weight, weight_scale, input_scale, packed, use_pdl, warmup_preq
            )
            if out is not None:
                return out
        if not cublas_fp8_aligned(*weight.shape):
            raise ValueError("No eligible low-M tactic or aligned FP8 scaled GEMM")
        if packed is None:
            packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, input_scale)
        return tuned_fp8_gemm_sm107(packed, weight, input_scale, weight_scale, x.dtype)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        packed: torch.Tensor | None,
        low_m: bool,
        use_pdl: bool,
        warmup_preq: bool,
    ) -> torch.Tensor:
        if packed is None:
            packed = (x.float() / input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        with true_fp32_matmul():
            return ((packed.float() @ weight.float().T) * input_scale * weight_scale).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        packed: torch.Tensor | None,
        low_m: bool,
        use_pdl: bool,
        warmup_preq: bool,
    ) -> None:
        assert x.ndim == weight.ndim == 2 and x.shape[1] == weight.shape[1]
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        assert weight.dtype == torch.float8_e4m3fn and weight.is_contiguous()
        assert input_scale.numel() == weight_scale.numel() == 1
        assert input_scale.dtype == weight_scale.dtype == torch.float32
        assert x.device == weight.device == input_scale.device == weight_scale.device
        if packed is not None:
            assert packed.dtype == weight.dtype and packed.shape == x.shape
            assert packed.device == x.device and packed.is_contiguous()


class RubinFp8PickedGemm(OpWrapper):
    """Project all K, V and index keys, but only the selected Q and index queries."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(why="empty selection still writes all keys", spec=dict(picks=(), preq=False)),
        Cell(why="picked rows in nonmonotonic order", spec=dict(picks=(7, 1, 3), preq=False)),
        Cell(why="pre-quantized repeated row", spec=dict(picks=(2, 0, 2), preq=True)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        pick_rows: torch.Tensor,
        original: MergedFp8Weights,
        split: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        packed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kv_w, kv_s, q_w, q_s = split
        scale, unit = original.input_scale, original.ws0
        q_cols, _, _, iq_cols, _ = original.segment_rows
        if packed is None:
            packed, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                x.contiguous(), scale
            )
        kv, ik = _cublas_rescale_split(
            packed, kv_w, scale, unit, kv_s, original.split_out - q_cols, x.dtype
        )
        if pick_rows.numel():
            q, iq = _cublas_rescale_split(
                packed.index_select(0, pick_rows), q_w, scale, unit, q_s, q_cols, x.dtype
            )
        else:
            q, iq = x.new_empty((0, q_cols)), x.new_empty((0, iq_cols))
        return kv, q, iq, ik

    def reference(
        self,
        x: torch.Tensor,
        pick_rows: torch.Tensor,
        original: MergedFp8Weights,
        split: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        packed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Use the original five matrices and their scalar scales, not the derived copies."""
        qkv, idx = _fp8_merged_ref(
            x,
            original.weight,
            original.weight_scales,
            original.input_scale,
            original.split_out,
            original.segment_rows,
            x_fp8=packed,
        )
        q_cols, _, _, iq_cols, _ = original.segment_rows
        q, kv = qkv[:, :q_cols], qkv[:, q_cols:]
        iq, ik = idx[:, :iq_cols], idx[:, iq_cols:]
        return kv, q[pick_rows], iq[pick_rows], ik

    def is_valid(
        self,
        x: torch.Tensor,
        pick_rows: torch.Tensor,
        original: MergedFp8Weights,
        split: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        packed: torch.Tensor | None = None,
    ) -> None:
        assert pick_rows.ndim == 1 and pick_rows.dtype in (torch.int32, torch.int64)
        assert pick_rows.device == x.device and bool(
            ((0 <= pick_rows) & (pick_rows < len(x))).all()
        )
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        if packed is not None:
            assert packed.shape == x.shape and packed.dtype == torch.float8_e4m3fn
            assert packed.is_contiguous() and packed.device == x.device
        q, k, v, iq, ik = original.segment_rows
        kv_w, kv_s, q_w, q_s = split
        assert original.split_out == q + k + v
        for w, scales, rows in ((kv_w, kv_s, k + v + ik), (q_w, q_s, q + iq)):
            assert w.shape == (rows, x.shape[1]) and w.dtype == torch.float8_e4m3fn
            assert scales.shape == (rows,) and scales.dtype == torch.float32
            assert w.device == scales.device == x.device


rubin_fp8_gemm = RubinFp8Gemm()
rubin_fp8_picked_gemm = RubinFp8PickedGemm()
