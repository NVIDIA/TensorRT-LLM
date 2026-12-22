# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Autotuned native CUTLASS MXFP8-by-MXFP8 GEMM via `trtllm::mxfp8_mxfp8_gemm_autotuned`."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmWeightLayout,
    GemmWeights,
    assert_gemm_weights_match_layout,
    build_mxfp8_gemm_weight_layout,
)

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul

_BLOCK = 32


def _pad_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def mxfp8_swizzled_scale_size(rows: int, k: int) -> int:
    """Expected 1-D byte length of 128x4 swizzled UE8M0 scales for `[rows, k]`."""
    return _pad_up(rows, 128) * _pad_up(k // _BLOCK, 4)


def dequantize_mxfp8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize `[rows, k]` float8_e4m3fn + 1-D 128x4 swizzled UE8M0 `uint8` scales to fp32."""
    rows, k = x.shape
    pad_r = _pad_up(rows, 128)
    pad_c = _pad_up(k // _BLOCK, 4)
    unswizzled = (
        scale.view(torch.uint8)
        .reshape(pad_r // 128, pad_c // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(pad_r, pad_c)[:rows, : k // _BLOCK]
    )
    factor = torch.pow(2.0, (unswizzled.to(torch.int32) - 127).to(torch.float32))
    return (
        x.view(torch.float8_e4m3fn).float().view(rows, k // _BLOCK, _BLOCK) * factor.unsqueeze(-1)
    ).view(rows, k)


class Mxfp8Mxfp8GemmAutotuned(OpWrapper):
    """`(act @ weight.T) * global_scale` for MXFP8 operands, autotuned over CUTLASS tactics.

    Args:
        act: contiguous `[M, K]` float8_e4m3fn activation.
        act_scale: contiguous 1-D `uint8` 128x4-swizzled UE8M0 scales (`pad128(M) * pad4(K/32)`).
        weight: contiguous `[N, K]` float8_e4m3fn weight (column-major `[K, N]` in CUTLASS).
        weight_scale: contiguous 1-D `uint8` 128x4-swizzled UE8M0 scales (`pad128(N) * pad4(K/32)`).
        global_scale: contiguous fp32 `[1]` epilogue multiplier.
        output_dtype: `torch.bfloat16`, `torch.float16`, or `torch.float32`.

    Returns:
        New contiguous `[M, N]` tensor of `output_dtype`.

    Fusion boundary: block-scaled MXFP8 GEMM and scalar `global_scale` epilogue only.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode 1 token, bf16 output, M=1",
            spec=dict(m=1, n=1536, k=2048, output_dtype=torch.bfloat16, scale=1.0),
        ),
        Cell(
            why="small verify batch M=16 with non-1.0 global_scale, bf16 output",
            spec=dict(m=16, n=2560, k=4096, output_dtype=torch.bfloat16, scale=1.25),
        ),
        Cell(
            why="prefill chunk M=2048 crossing multiple 128-row scale tiles, fp16 output",
            spec=dict(m=2048, n=1024, k=2048, output_dtype=torch.float16, scale=1.0),
        ),
        Cell(
            why="fp32 output support at M=64",
            spec=dict(m=64, n=512, k=1024, output_dtype=torch.float32, scale=0.75),
        ),
    )

    note = """
    Preconditions enforced by the op: CUDA contiguous inputs (`float8_e4m3fn` for `act` /
    `weight`, `uint8` for `act_scale` / `weight_scale`, `float32` for `global_scale`),
    matching K divisible by 32, N divisible by 32, `output_dtype` in (fp16, bf16, fp32).

    Silent hazards guarded in `is_valid`:
    - `act_scale` / `weight_scale` shorter or unswizzled 2-D tensors (CUTLASS reads flat
      from `data_ptr()` without checking the swizzled element count)
    - `global_scale` with `numel() != 1` (kernel reads `[0]` only)
    - data pointers off 16-byte alignment (TMA/MMA loads require 16-byte aligned pointers)
    """

    @staticmethod
    def weight_layout() -> GemmWeightLayout:
        """Expected ``GemmWeightLayout`` (E4M3 ``[N, K]`` + 1D 128x4 swizzled UE8M0 scales)."""
        return build_mxfp8_gemm_weight_layout(
            swizzled=True, n_align=32, k_align=32, weight_ptr_align=16, scale_ptr_align=16
        )

    def __call__(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        global_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
            if global_scale is None:
                global_scale = weights.alpha
        assert weight is not None and weight_scale is not None and global_scale is not None, (
            "weight, weight_scale, and global_scale (or GemmWeights bundle) are required"
        )
        return torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned(
            act, act_scale, weight, weight_scale, global_scale, output_dtype
        )

    def reference(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        global_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> torch.Tensor:
        """Dequantize both MXFP8 operands in fp32, true-fp32 matmul, multiply `global_scale`, cast."""
        if weights is not None:
            weight = weights.weight
            weight_scale = weights.weight_scale
            if global_scale is None:
                global_scale = weights.alpha
        assert weight is not None and weight_scale is not None and global_scale is not None
        with true_fp32_matmul():
            out = dequantize_mxfp8(act, act_scale) @ dequantize_mxfp8(weight, weight_scale).t()
        return (out * global_scale.float().reshape(())).to(output_dtype)

    def is_valid(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: Optional[torch.Tensor],
        weight_scale: Optional[torch.Tensor],
        global_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        *,
        weights: Optional[GemmWeights] = None,
    ) -> None:
        del output_dtype
        if weights is not None and global_scale is None:
            global_scale = weights.alpha
        assert act.dim() == 2, "act must be 2-D"
        m, k = act.shape
        assert k % _BLOCK == 0
        assert act_scale.dim() == 1 and act_scale.numel() == mxfp8_swizzled_scale_size(m, k), (
            f"act_scale must be 1-D swizzled UE8M0 of size {mxfp8_swizzled_scale_size(m, k)}, "
            f"got shape {tuple(act_scale.shape)}"
        )
        assert global_scale is not None and global_scale.numel() == 1, (
            f"global_scale must have 1 element, got {None if global_scale is None else global_scale.numel()}"
        )
        assert act.data_ptr() % 16 == 0 and act_scale.data_ptr() % 16 == 0
        expected_layout = Mxfp8Mxfp8GemmAutotuned.weight_layout()
        assert_gemm_weights_match_layout(
            expected_layout,
            weight=weight,
            weight_scale=weight_scale,
            hidden_size=k,
            weights=weights,
        )


mxfp8_mxfp8_gemm_autotuned = Mxfp8Mxfp8GemmAutotuned()
