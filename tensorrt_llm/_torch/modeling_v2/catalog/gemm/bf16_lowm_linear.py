# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Low-M BF16 warp-MMA linear projection (`low_m_gemm.bf16_lowm_linear`)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modules.low_m_gemm import bf16_lowm_linear as _bf16_lowm_linear

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul


class Bf16LowmLinear(OpWrapper):
    """``x @ weight.T`` for small-M BF16 ``x [M, K]`` and ``weight [N, K]``.

    Runs the shared Blackwell/Rubin warp-MMA kernel (``low_m_gemm.bf16_lowm_linear``),
    accumulating products in FP32 and rounding once to ``out_dtype`` (``torch.float32`` or
    ``torch.bfloat16``).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode row, FP32 output", spec=dict(m=1, n=32, k=5120, out_dtype=torch.float32)
        ),
        Cell(
            why="M=6 speculative verify, BF16 output",
            spec=dict(m=6, n=1024, k=5120, out_dtype=torch.bfloat16),
        ),
        Cell(
            why="M=17 crossing exact row buckets into padded staging",
            spec=dict(m=17, n=512, k=4096, out_dtype=torch.bfloat16),
        ),
        Cell(
            why="M=64 upper row limit of the low-M warp-MMA kernel",
            spec=dict(m=64, n=1024, k=5120, out_dtype=torch.bfloat16),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.modules.low_m_gemm.bf16_lowm_linear`` (backed by
    ``lowm_fp8_mma_gemm.LowMFp8MmaGemmKernel`` with ``bf16_weights=True``). Intended for
    small decode/verify row counts ``1 <= M <= 64``, ``N % 8 == 0``, ``K % 64 == 0``, with
    contiguous 16-byte-aligned BF16 operands.
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return _bf16_lowm_linear(x, weight, out_dtype=out_dtype)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Exact FP32 matmul (TF32 off) cast once to ``out_dtype``."""
        with true_fp32_matmul():
            return (x.float() @ weight.float().t()).to(out_dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        out_dtype: torch.dtype = torch.float32,
    ) -> None:
        assert x.dim() == 2 and weight.dim() == 2, "x and weight must be 2D"
        m, k = x.shape
        n, wk = weight.shape
        assert wk == k, f"K mismatch: x has {k}, weight has {wk}"
        assert 0 < m <= 64, f"bf16_lowm_linear supports 1 <= M <= 64, got {m}"
        assert n > 0 and n % 8 == 0, f"N must be a positive multiple of 8, got {n}"
        assert k > 0 and k % 64 == 0, f"K must be a positive multiple of 64, got {k}"
        assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16, (
            "x and weight must be bfloat16"
        )
        assert out_dtype in (torch.float32, torch.bfloat16), (
            f"out_dtype must be float32 or bfloat16, got {out_dtype}"
        )
        assert x.is_cuda and weight.is_cuda and x.device == weight.device, (
            "x and weight must be on the same CUDA device"
        )
        assert x.is_contiguous() and weight.is_contiguous(), "x and weight must be contiguous"
        assert x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0, (
            "x and weight must be 16-byte aligned"
        )


bf16_lowm_linear = Bf16LowmLinear()
