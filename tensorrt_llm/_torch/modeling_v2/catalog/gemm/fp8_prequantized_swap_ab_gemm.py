# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM prequantized FP8 block-scale Swap-AB GEMM (`trtllm::fp8_prequantized_swap_ab_gemm`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul


def _per_element_scale(scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    shifts = torch.tensor((0, 8, 16, 24), dtype=torch.int32, device=scale.device)
    exponent = ((scale.unsqueeze(-1) >> shifts) & 0xFF).reshape(rows, -1)[:, : k // 128]
    return (exponent << 23).view(torch.float32).repeat_interleave(128, dim=1)


class Fp8PrequantizedSwapAbGemm(OpWrapper):
    """``(activation * a_scale) @ (weight * w_scale).T`` via DeepGEMM ``fp8_gemm_nt``.

    ``activation`` is ``float8_e4m3fn [M, K]`` paired with packed ``int32`` MN-major 1x128 UE8M0
    scales (from ``fp8_quantize_1x128_packed_ue8m0(..., use_r128c4_layout=False)`` or
    ``silu_and_mul_fp8_quantize_1x128_packed_ue8m0``). ``weight`` is ``float8_e4m3fn [N, K]``
    with packed ``int32`` MN-major 128x128 UE8M0 scales.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode row, 128-aligned K",
            spec=dict(m=1, n=1024, k=4096, disable_ue8m0_cast=True),
        ),
        Cell(
            why="M=17 crossing 16-row DeepGEMM tile window, K=768 partial int32 scale word",
            spec=dict(m=17, n=1536, k=768, disable_ue8m0_cast=True),
        ),
        Cell(
            why="M=256 prefill-sized batch, disable_ue8m0_cast=False on packed int32 scales",
            spec=dict(m=256, n=2048, k=4096, disable_ue8m0_cast=False),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.fp8_prequantized_swap_ab_gemm`` (DeepGEMM ``fp8_gemm_nt``).
    Requires ``output_dtype == torch.bfloat16``, ``K % 128 == 0``, ``N % 128 == 0``, and
    MN-major ``int32`` packed UE8M0 scales (``scale.stride(-2) == 1`` when ``rows > 1``).
    """

    def __call__(
        self,
        activation: torch.Tensor,
        activation_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        disable_ue8m0_cast: bool = False,
    ) -> torch.Tensor:
        return torch.ops.trtllm.fp8_prequantized_swap_ab_gemm(
            activation,
            activation_scale,
            weight,
            weight_scale,
            output_dtype=output_dtype,
            disable_ue8m0_cast=disable_ue8m0_cast,
        )

    def reference(
        self,
        activation: torch.Tensor,
        activation_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        disable_ue8m0_cast: bool = False,
    ) -> torch.Tensor:
        del disable_ue8m0_cast
        m, k = activation.shape
        n = weight.shape[0]
        a = activation.float() * _per_element_scale(activation_scale, m, k)
        w = weight.float() * _per_element_scale(weight_scale, n, k)
        with true_fp32_matmul():
            return (a @ w.t()).to(output_dtype)

    def is_valid(
        self,
        activation: torch.Tensor,
        activation_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        disable_ue8m0_cast: bool = False,
    ) -> None:
        del disable_ue8m0_cast
        assert output_dtype == torch.bfloat16, f"requires bfloat16 output, got {output_dtype}"
        assert activation.dim() == 2 and weight.dim() == 2, "activation and weight must be 2D"
        m, k = activation.shape
        n, wk = weight.shape
        assert wk == k and min(m, n, k) > 0, (
            f"shape mismatch: activation ({m}, {k}), weight ({n}, {wk})"
        )
        assert k % 128 == 0 and n % 128 == 0, "requires K % 128 == 0 and N % 128 == 0"
        assert activation.dtype == torch.float8_e4m3fn and weight.dtype == torch.float8_e4m3fn
        assert activation_scale.dtype == torch.int32 and weight_scale.dtype == torch.int32, (
            "activation_scale and weight_scale must be packed int32 UE8M0 tensors"
        )
        assert activation_scale.dim() == 2 and weight_scale.dim() == 2
        assert activation.stride(-1) == 1 and weight.stride(-1) == 1
        assert weight_scale.stride(-2) == 1 or n == 1, "weight_scale must be MN-major"
        assert all(t.is_cuda for t in (activation, activation_scale, weight, weight_scale)), (
            "all operands must be on CUDA"
        )


fp8_prequantized_swap_ab_gemm = Fp8PrequantizedSwapAbGemm()
