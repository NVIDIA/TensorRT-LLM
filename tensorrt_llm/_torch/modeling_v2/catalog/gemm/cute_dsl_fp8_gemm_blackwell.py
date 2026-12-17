# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell CuTe DSL 1x128 x 128x128 FP8 blockwise GEMM (`trtllm::cute_dsl_fp8_gemm_blackwell`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul

_BLOCK = 128


def _ceil_blocks(n: int) -> int:
    return (n + _BLOCK - 1) // _BLOCK


class CuteDslFp8GemmBlackwell(OpWrapper):
    """``(input * input_scale) @ (weight * weight_scale).T`` in BF16.

    ``input`` is ``float8_e4m3fn [M, K]``, ``input_scale`` is K-block-major ``float32
    [ceil(K/128), M]`` (matching ``fp8_quantize_1x128`` on SM100/SM103), ``weight`` is
    ``float8_e4m3fn [N, K]``, and ``weight_scale`` is ``float32 [ceil(N/128), ceil(K/128)]``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="M=1 single decode row", spec=dict(m=1, n=1024, k=4096)),
        Cell(why="M=200 one full and one partial 128-row tile", spec=dict(m=200, n=2048, k=4096)),
        Cell(
            why="N not a multiple of 128 (partial weight scale tile)",
            spec=dict(m=64, n=576, k=1536),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell`` (``Sm100BlockwiseGemmKernel``).
    The kernel reads all four operands through raw pointers with fixed dense layouts without
    checking shapes against each other; ``is_valid`` enforces matching shapes, K-block-major
    ``input_scale``, 16-byte alignment, and ``output_dtype == torch.bfloat16``.
    """

    def __call__(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
    ) -> torch.Tensor:
        return torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell(
            input,
            weight,
            input_scale,
            weight_scale,
            output_dtype=output_dtype,
            use_tvm_ffi=use_tvm_ffi,
        )

    def reference(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
    ) -> torch.Tensor:
        del use_tvm_ffi
        n, k = weight.shape
        a = input.float() * input_scale.float().t().repeat_interleave(_BLOCK, dim=1)[:, :k]
        w = (
            weight.float()
            * weight_scale.float()
            .repeat_interleave(_BLOCK, dim=0)[:n]
            .repeat_interleave(_BLOCK, dim=1)[:, :k]
        )
        with true_fp32_matmul():
            return (a @ w.t()).to(output_dtype)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
    ) -> None:
        del use_tvm_ffi
        assert output_dtype == torch.bfloat16, f"requires bfloat16 output, got {output_dtype}"
        assert input.dim() == 2 and weight.dim() == 2, "input and weight must be 2D"
        m, k = input.shape
        n, wk = weight.shape
        assert wk == k and min(m, n, k) > 0, f"shape mismatch: input ({m}, {k}), weight ({n}, {wk})"
        assert k % 16 == 0 and n % 8 == 0, f"requires K % 16 == 0 and N % 8 == 0, got ({n}, {k})"
        assert input.dtype == torch.float8_e4m3fn and weight.dtype == torch.float8_e4m3fn
        assert input_scale.dtype == torch.float32 and weight_scale.dtype == torch.float32
        assert input_scale.shape == (_ceil_blocks(k), m), (
            f"input_scale must be ({_ceil_blocks(k)}, {m}), got {tuple(input_scale.shape)}"
        )
        assert weight_scale.shape == (_ceil_blocks(n), _ceil_blocks(k)), (
            f"weight_scale must be ({_ceil_blocks(n)}, {_ceil_blocks(k)}), "
            f"got {tuple(weight_scale.shape)}"
        )
        assert all(
            t.is_cuda and t.is_contiguous() for t in (input, weight, input_scale, weight_scale)
        ), "all operands must be contiguous CUDA tensors"
        assert all(t.data_ptr() % 16 == 0 for t in (input, weight, input_scale, weight_scale)), (
            "all operands must be 16-byte aligned"
        )


cute_dsl_fp8_gemm_blackwell = CuteDslFp8GemmBlackwell()
