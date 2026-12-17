# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUTLASS W4A16 (INT4 weight-only) GEMM (`trtllm::weight_only_quant_gemm`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul

_WEIGHT_DTYPE = torch.quint4x2


class W4a16WeightOnlyQuantGemm(OpWrapper):
    """``activation @ dequant(weight, weight_scale)`` for BF16/FP16 activations and INT4 weights.

    Wraps ``torch.ops.trtllm.weight_only_quant_gemm`` fixed to ``torch.quint4x2`` (W4A16)
    per-column weight quantization: ``weight`` is the CUTLASS-preprocessed ``int8`` tensor
    produced by ``_symmetric_quantize_last_axis_of_batched_matrix(..., torch.quint4x2)``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode M=7 BF16 x INT4 weight-only projection",
            spec=dict(m=7, k=2048, n=1024, dtype=torch.bfloat16),
        ),
        Cell(
            why="mid-batch M=64 FP16 x INT4 weight-only projection",
            spec=dict(m=64, k=4096, n=1024, dtype=torch.float16),
        ),
        Cell(
            why="prefill M=512 BF16 x INT4 weight-only projection",
            spec=dict(m=512, k=1024, n=1024, dtype=torch.bfloat16),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.weight_only_quant_gemm`` with ``weight_dtype=torch.quint4x2``.
    Because ``weight`` is packed in CUTLASS's tile-interleaved INT4 layout, ``reference``
    raises ``NotImplementedError`` and the unit test computes the exact FP32 reference from
    the unpacked INT8 weights prior to CUTLASS packing.
    """

    def __call__(
        self,
        activation: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype | None = None,
        output_buffer_kind: int = 0,
    ) -> torch.Tensor:
        out_dt = output_dtype if output_dtype is not None else activation.dtype
        return torch.ops.trtllm.weight_only_quant_gemm(
            activation,
            weight,
            _WEIGHT_DTYPE,
            weight_scale,
            out_dt,
            output_buffer_kind,
        )

    def reference(
        self,
        activation: torch.Tensor,
        weight_unpacked: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype | None = None,
        output_buffer_kind: int = 0,
    ) -> torch.Tensor:
        """Documented mirroring exception: takes unpacked ``int8`` ``[K, N]`` weights before CUTLASS packing."""
        del output_buffer_kind
        out_dt = output_dtype if output_dtype is not None else activation.dtype
        with true_fp32_matmul():
            return (activation.float() @ (weight_unpacked.float() * weight_scale.float())).to(
                out_dt
            )

    def is_valid(
        self,
        activation: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype | None = None,
        output_buffer_kind: int = 0,
    ) -> None:
        del output_buffer_kind
        assert activation.dim() == 2 and weight.dim() == 2 and weight_scale.dim() == 1, (
            "activation and weight must be 2D, weight_scale must be 1D"
        )
        m, k = activation.shape
        n = weight_scale.shape[0]
        assert min(m, k, n) > 0, f"expected positive dimensions, got ({m}, {k}, {n})"
        assert k % 64 == 0 and n % 64 == 0, f"requires K % 64 == 0 and N % 64 == 0, got ({k}, {n})"
        assert activation.dtype in (torch.bfloat16, torch.float16)
        assert weight.dtype == torch.int8, (
            f"preprocessed W4A16 weight must be int8, got {weight.dtype}"
        )
        assert weight_scale.dtype == activation.dtype, (
            f"weight_scale dtype {weight_scale.dtype} must match activation {activation.dtype}"
        )
        out_dt = output_dtype if output_dtype is not None else activation.dtype
        assert out_dt == activation.dtype, "output_dtype must match activation.dtype"
        assert all(t.is_cuda and t.is_contiguous() for t in (activation, weight, weight_scale)), (
            "all operands must be contiguous CUDA tensors"
        )


w4a16_weight_only_quant_gemm = W4a16WeightOnlyQuantGemm()
