# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell CuTe DSL persistent Swap-AB MXFP8 GEMM (`MXFP8SwapABGemmRunner`)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_mxfp8_gemm_weight_layout,
)
from tensorrt_llm._torch.modules.mxfp8_swapab import MXFP8SwapABGemmRunner

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul

_BLOCK = 32


def _pad_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def _unswizzle_scales(flat: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    cols = k // _BLOCK
    pr, pc = _pad_up(rows, 128), _pad_up(cols, 4)
    return (
        flat.view(torch.uint8)
        .reshape(pr // 128, pc // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(pr, pc)[:rows, :cols]
    )


def _decode_ue8m0(byte: torch.Tensor) -> torch.Tensor:
    bits = byte.to(torch.int32) << 23
    return torch.where(byte > 0, bits.view(torch.float32), 2.0**-127)


class Mxfp8SwapabGemm(OpWrapper):
    """``act @ weight.T`` with swapped operands (``B @ A.T``) on persistent tcgen05 MXFP8 tiles.

    ``act`` and ``weight`` are contiguous ``float8_e4m3fn`` ``[M, K]`` and ``[N, K]``;
    ``act_scale`` and ``weight_scale`` are 128x4-swizzled UE8M0 byte buffers (``uint8`` or
    ``float8_e8m0fnu``). Returns a contiguous ``[M, N]`` BF16 tensor.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode row with swapped persistent MXFP8 tiles", spec=dict(m=1, n=512, k=2048)
        ),
        Cell(
            why="M=37 unaligned row count across 128-row scale tiles",
            spec=dict(m=37, n=1024, k=4096),
        ),
        Cell(why="M=256 upper swap-AB cold-L2 decode regime", spec=dict(m=256, n=2048, k=4096)),
    )

    note = """
    Wraps ``tensorrt_llm._torch.modules.mxfp8_swapab.MXFP8SwapABGemmRunner`` via ``AutoTuner``.
    Requires ``K % 32 == 0``, ``N % 8 == 0``, 32-byte alignment on ``act`` / ``weight``,
    16-byte alignment on ``act_scale`` / ``weight_scale``, and ``output_dtype == torch.bfloat16``.
    Warm up before CUDA-graph capture because novel ``(tiler, cluster)`` variants JIT-compile.
    """

    @staticmethod
    def weight_layout() -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (32B-aligned E4M3 ``[N, K]`` + 1D 128x4 UE8M0 scales)."""
        return build_mxfp8_gemm_weight_layout(
            swizzled=True, n_align=8, k_align=32, weight_ptr_align=32, scale_ptr_align=16
        )

    def __call__(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
        assert weight is not None and weight_scale is not None, (
            "weight and weight_scale (or GemmWeights bundle) are required"
        )
        runner = MXFP8SwapABGemmRunner(output_dtype)
        inputs = [act, act_scale, weight, weight_scale]
        _, best_tactic = AutoTuner.get().choose_one(
            "trtllm::mxfp8_swapab_gemm",
            [runner],
            MXFP8SwapABGemmRunner.tuning_config,
            inputs,
        )
        return runner(inputs=inputs, tactic=best_tactic)

    def reference(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        """Exact FP32 matmul (TF32 off) over dequantized E4M3 x UE8M0 operands."""
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
        assert weight is not None and weight_scale is not None
        m, k = act.shape
        n = weight.shape[0]
        a_sf = _decode_ue8m0(_unswizzle_scales(act_scale, m, k)).repeat_interleave(_BLOCK, dim=1)
        w_sf = _decode_ue8m0(_unswizzle_scales(weight_scale, n, k)).repeat_interleave(_BLOCK, dim=1)
        with true_fp32_matmul():
            return ((act.float() * a_sf) @ (weight.float() * w_sf).t()).to(output_dtype)

    def is_valid(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype = torch.bfloat16,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        assert output_dtype == torch.bfloat16, f"requires bfloat16 output, got {output_dtype}"
        assert act.dim() == 2, "act must be 2D"
        m, k = act.shape
        assert min(m, k) > 0 and k % 32 == 0 and act.dtype == torch.float8_e4m3fn
        e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
        assert act_scale.dtype in (torch.uint8, e8m0)
        assert (
            act.is_cuda and act.is_contiguous() and act_scale.is_cuda and act_scale.is_contiguous()
        )
        assert act.data_ptr() % 32 == 0 and act_scale.data_ptr() % 16 == 0
        need_a = _pad_up(m, 128) * _pad_up(k // 32, 4)
        assert act_scale.numel() >= need_a, (
            "scale buffers smaller than padded 128x4 swizzled requirement"
        )
        expected_layout = Mxfp8SwapabGemm.weight_layout()
        assert_gemm_weights_match_layout(
            expected_layout,
            weight=weight,
            weight_scale=weight_scale,
            hidden_size=k,
            weights=weights,
        )


mxfp8_swapab_gemm = Mxfp8SwapabGemm()
