# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 fused BF16->FP8 tcgen05 low-M GEMV ops consuming native DeepGEMM UE8M0 weights."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fused_fp8_quant_gemv_sm103 import (  # noqa: E501
    fused_fp8_quant_gemv_sm103,
    fused_swiglu_fp8_quant_gemv_sm103,
    precompile_fused_fp8_gemv_sm103,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)

__all__ = [
    "FusedFp8QuantGemv",
    "FusedSwigluFp8QuantGemv",
    "fused_fp8_quant_gemv",
    "fused_swiglu_fp8_quant_gemv",
    "precompile_fused_fp8_gemv_sm103",
    "precompile_winning_fp8_gemv_sm103",
    "should_use_fused_fp8_gemv",
    "should_use_fused_swiglu_fp8_gemv",
]

# SM103 Cold-L2 verified winning (N, K) -> max M ceilings over DeepGEMM + fp8_quantize.
_SM103_FUSED_FP8_GEMV_MAX_M: dict[tuple[int, int], int] = {
    (2048, 6144): 16,
    (3072, 6144): 4,
    (4096, 6144): 4,
    (6144, 2048): 4,
}
_SM103_FUSED_SWIGLU_FP8_MAX_M: dict[tuple[int, int], int] = {
    (6144, 1536): 8,
}
_PRECOMPILE_M_VALS = (1, 2, 3, 4, 6, 8, 12, 16)


def should_use_fused_fp8_gemv(m: int, n: int, k: int) -> bool:
    """Whether SM103 Cold-L2 benchmarks show FusedFp8QuantGemv beats DeepGEMM at ``(m, n, k)``."""
    return 1 <= m <= _SM103_FUSED_FP8_GEMV_MAX_M.get((n, k), 0)


def should_use_fused_swiglu_fp8_gemv(m: int, n: int, k: int) -> bool:
    """Whether SM103 Cold-L2 benchmarks show FusedSwigluFp8QuantGemv beats DeepGEMM at ``(m, n, k)``."""
    return 1 <= m <= _SM103_FUSED_SWIGLU_FP8_MAX_M.get((n, k), 0)


def precompile_winning_fp8_gemv_sm103(
    device_idx: int,
    shapes: frozenset[tuple[int, int]] | tuple[tuple[int, int], ...],
    *,
    swiglu_shapes: frozenset[tuple[int, int]] | tuple[tuple[int, int], ...] = (),
    max_num_tokens: int = 16384,
    streams: tuple[torch.cuda.Stream, ...] = (),
) -> None:
    """Precompile only the `(M, N, K)` FusedFp8 GEMV kernels that beat DeepGEMM on SM103."""
    for n, k in shapes:
        max_m = min(_SM103_FUSED_FP8_GEMV_MAX_M.get((n, k), 0), max_num_tokens)
        m_vals = tuple(m for m in _PRECOMPILE_M_VALS if m <= max_m)
        if m_vals:
            precompile_fused_fp8_gemv_sm103(device_idx, m_vals, ((n, k),), streams=streams)
    for n, k in swiglu_shapes:
        max_m = min(_SM103_FUSED_SWIGLU_FP8_MAX_M.get((n, k), 0), max_num_tokens)
        m_vals = tuple(m for m in _PRECOMPILE_M_VALS if m <= max_m)
        if m_vals:
            precompile_fused_fp8_gemv_sm103(
                device_idx, m_vals, (), swiglu_shapes=((n, k),), streams=streams
            )


class FusedFp8QuantGemv(OpWrapper):
    """Fused ``1x128 UE8M0 FP8 quantize(x) @ weight.T`` for low-M SM103 projections."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="TP4 decode wq M=4 (N=2048, K=6144)", spec=dict(m=4, n=2048, k=6144)),
        Cell(why="TP4 decode wo M=16 (N=6144, K=2048)", spec=dict(m=16, n=6144, k=2048)),
        Cell(
            why="TP4 decode shared gate_up M=64 (N=2048, K=6144)", spec=dict(m=64, n=2048, k=6144)
        ),
        Cell(why="DEP4 decode wq M=32 (N=8192, K=6144)", spec=dict(m=32, n=8192, k=6144)),
    )

    def __call__(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        return fused_fp8_quant_gemv_sm103(input, weight, weight_scale)

    def reference(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        codes, scale = fp8_quantize_1x128_packed_ue8m0.reference(input)
        return fp8_prequantized_swap_ab_gemm.reference(
            codes, scale, weight, weight_scale, torch.bfloat16, True
        )

    def is_valid(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> None:
        if input.dtype != torch.bfloat16 or input.dim() != 2 or input.stride(-1) != 1:
            raise ValueError("input must be 2-D unit-stride bfloat16")
        if (
            weight.dtype != torch.float8_e4m3fn
            or weight.dim() != 2
            or weight.shape[1] != input.shape[1]
        ):
            raise ValueError("weight must be 2-D float8_e4m3fn matching input K")
        if (
            weight_scale.dtype != torch.int32
            or weight_scale.dim() != 2
            or weight_scale.shape[0] != weight.shape[0]
        ):
            raise ValueError("weight_scale must be [N, ceil(K/512)] int32")


class FusedSwigluFp8QuantGemv(OpWrapper):
    """Fused ``silu(gate) * up -> 1x128 UE8M0 FP8 quantize -> weight.T`` for SM103 shared/dense MLP."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="TP4 shared mlp_dn M=4 (N=6144, K=1024)", spec=dict(m=4, n=6144, k=1024)),
        Cell(why="TP4 shared mlp_dn M=64 (N=6144, K=1024)", spec=dict(m=64, n=6144, k=1024)),
        Cell(why="DEP4 shared mlp_dn M=32 (N=6144, K=4096)", spec=dict(m=32, n=6144, k=4096)),
    )

    def __call__(
        self,
        gate_up: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        return fused_swiglu_fp8_quant_gemv_sm103(gate_up, weight, weight_scale)

    def reference(
        self,
        gate_up: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> torch.Tensor:
        k = gate_up.shape[1] // 2
        g, u = gate_up[:, :k].float(), gate_up[:, k:].float()
        act = (torch.nn.functional.silu(g) * u).to(torch.bfloat16)
        codes, scale = fp8_quantize_1x128_packed_ue8m0.reference(act)
        return fp8_prequantized_swap_ab_gemm.reference(
            codes, scale, weight, weight_scale, torch.bfloat16, True
        )

    def is_valid(
        self,
        gate_up: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> None:
        if gate_up.dtype != torch.bfloat16 or gate_up.dim() != 2 or gate_up.stride(-1) != 1:
            raise ValueError("gate_up must be 2-D unit-stride bfloat16")
        if gate_up.shape[1] != 2 * weight.shape[1]:
            raise ValueError("gate_up width must be 2 * weight K")
        if weight.dtype != torch.float8_e4m3fn or weight.dim() != 2:
            raise ValueError("weight must be 2-D float8_e4m3fn")
        if (
            weight_scale.dtype != torch.int32
            or weight_scale.dim() != 2
            or weight_scale.shape[0] != weight.shape[0]
        ):
            raise ValueError("weight_scale must be [N, ceil(K/512)] int32")


fused_fp8_quant_gemv = FusedFp8QuantGemv()
fused_swiglu_fp8_quant_gemv = FusedSwigluFp8QuantGemv()
