# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Low-M BF16 x UE8M0 block-scale FP8 GEMM (`trtllm::fp8_block_scale_low_m_gemm`)."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul

_MAX_M = 256


def _unpack_weight_scales(weight_scale: torch.Tensor, n: int, k: int) -> torch.Tensor:
    shifts = torch.tensor((0, 8, 16, 24), dtype=torch.int32, device=weight_scale.device)
    exp = ((weight_scale.unsqueeze(-1) >> shifts) & 0xFF).reshape(n, -1)[:, : k // 128]
    return (exp << 23).view(torch.float32).repeat_interleave(128, dim=1)


class Fp8BlockScaleLowMGemm(OpWrapper):
    """``bf16((input (* gate)) @ dequant(weight, weight_scale).T)`` (+ optional ``sigmoid``).

    ``input`` is BF16 ``[M, K]`` (``1 <= M <= 256``), ``weight`` is ``float8_e4m3fn [N, K]``,
    and ``weight_scale`` is packed ``int32`` UE8M0 scales (``pack_block_scale_from_mxfp8_layout``
    or ``transform_sf_into_required_layout(..., recipe=(1, 128, 128), is_sfa=False)``).
    Quantizes activations internally to MXFP8 (1x32 UE8M0) in-kernel.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="M=1 decode row without gate or sigmoid", spec=dict(m=1, n=512, k=2048)),
        Cell(
            why="M=8 with gate multiplication (sigmoid_gate * input)",
            spec=dict(m=8, n=512, k=4096, use_gate=True),
        ),
        Cell(
            why="M=32 with fused sigmoid output epilogue",
            spec=dict(m=32, n=512, k=2048, use_sigmoid=True),
        ),
        Cell(
            why="M=128 mid-M regime",
            spec=dict(m=128, n=1024, k=2048),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.fp8_block_scale_low_m_gemm``. Supports ``1 <= M <= 256``,
    ``K % 128 == 0``, ``N % 128 == 0``, contiguous BF16 ``input``, contiguous E4M3 ``weight``,
    and MN-major ``int32`` ``weight_scale``.
    """

    def __call__(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        gate: Optional[torch.Tensor] = None,
        sigmoid: bool = False,
    ) -> torch.Tensor:
        return torch.ops.trtllm.fp8_block_scale_low_m_gemm(
            input,
            weight,
            weight_scale,
            gate=gate,
            sigmoid=sigmoid,
        )

    def reference(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        gate: Optional[torch.Tensor] = None,
        sigmoid: bool = False,
    ) -> torch.Tensor:
        n, k = weight.shape
        x = input.float() if gate is None else (input.float() * gate.float())
        w = weight.float() * _unpack_weight_scales(weight_scale, n, k)
        with true_fp32_matmul():
            out = x @ w.t()
        if sigmoid:
            out = torch.sigmoid(out)
        return out.to(torch.bfloat16)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        gate: Optional[torch.Tensor] = None,
        sigmoid: bool = False,
    ) -> None:
        del sigmoid
        assert input.dim() == 2 and weight.dim() == 2, "input and weight must be 2D"
        m, k = input.shape
        n, wk = weight.shape
        assert wk == k and 0 < m <= _MAX_M, (
            f"requires 1 <= M <= {_MAX_M} and matching K, got input ({m}, {k}), weight ({n}, {wk})"
        )
        assert n > 0 and n % 128 == 0 and k > 0 and k % 128 == 0, (
            f"requires N % 128 == 0 and K % 128 == 0, got ({n}, {k})"
        )
        assert input.dtype == torch.bfloat16 and weight.dtype == torch.float8_e4m3fn
        assert weight_scale.dtype == torch.int32 and weight_scale.dim() == 2
        if gate is not None:
            assert gate.shape == input.shape and gate.dtype == torch.bfloat16, (
                f"gate.shape {tuple(gate.shape)} / dtype {gate.dtype} must match input "
                f"{tuple(input.shape)} bfloat16"
            )
            assert gate.is_cuda and gate.is_contiguous()
        assert all(t.is_cuda and t.is_contiguous() for t in (input, weight)), (
            "input and weight must be contiguous CUDA tensors"
        )
        assert weight_scale.is_cuda and (weight_scale.stride(-2) == 1 or n == 1)


fp8_block_scale_low_m_gemm = Fp8BlockScaleLowMGemm()
