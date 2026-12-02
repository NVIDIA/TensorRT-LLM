# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 matmul for a narrow projection: the GDN in_proj_ba (N = 96, K = 5120).

For an output width this small cuBLAS on SM120 picks a 16x16-tile WMMA kernel that
launches N/16 CTAs walking K serially (M 2-4), a dot + reduce pair (M = 1), or split-K
plus a separate reduce (M 5-16) -- all latency-bound on a 1 MB weight. Up to
`GEMV_MAX_ROWS` rows the op runs a Triton CUDA-core GEMV instead (``_small_n_gemv``: one
program per (weight row, activation row), the whole K unrolled, one short launch); above
it, cuBLAS (``trtllm::cublas_mm``).
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ._small_n_gemv import small_n_gemv

#: Rows up to which the CUDA-core GEMV runs; cuBLAS above. A measured crossover on this
#: GPU (188 SMs) for in_proj_ba's shape.
GEMV_MAX_ROWS = 16


def _cell(why: str, m: int) -> Cell:
    return Cell(why=why, spec=dict(m=m, n=96, k=5120))


class SmallNBf16Mm(OpWrapper):
    """``x @ weight.T`` in BF16 with fp32 accumulation, one rounding: ``x`` ``[M, K]``,
    ``weight`` ``[N, K]`` (the stored weight), a fresh ``[M, N]`` BF16 result."""

    ARCHS = frozenset({Arch.SM_120})

    # GDN in_proj_ba (2 x 48 value heads = 96 outputs, hidden 5120) at every row count; it
    # runs on the auxiliary stream beside in_proj_qkvz in captured decode steps and in
    # eager steps of 2048 rows and more.
    CELLS: tuple[Cell, ...] = (
        _cell("decode M=1: the GEMV, one activation row", 1),
        _cell("decode M=2: the GEMV where cuBLAS walks K in 16x16 WMMA tiles", 2),
        _cell("decode M=4: the GEMV, cuBLAS's last WMMA row", 4),
        _cell("decode M=9: the GEMV where cuBLAS would split K", 9),
        _cell("decode M=16: the GEMV's last row", 16),
        _cell("M=17: cuBLAS's first row", 17),
        _cell("decode M=128 (c128): cuBLAS at the largest decode batch", 128),
        _cell("prefill M=2048: cuBLAS forked onto the auxiliary stream", 2048),
        _cell("prefill M=8192 (max_num_tokens): cuBLAS over a full chunk", 8192),
    )

    note = """
    Metadata consumed: none.

    Preconditions: BF16 operands, unit inner stride on both (`weight` the stored `[N, K]`
    tensor, not its transpose); up to `GEMV_MAX_ROWS` rows K a multiple of 256 (the GEMV
    launcher asserts), above them contiguous operands (cuBLAS reads both as dense rows).

    Numerics: products and sums in fp32, one rounding, on both kernels. The GEMV sums
    per-thread partials over the unrolled K steps, then a fixed tree; cuBLAS in its own
    order. Both are bitwise repeatable.

    Compilation: the GEMV is Triton JIT on the first call per (K, dtypes); make it before
    CUDA-graph capture (the engine's warmup does).
    """

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= GEMV_MAX_ROWS:
            return small_n_gemv(x, weight)
        return torch.ops.trtllm.cublas_mm(x, weight.t(), None, None, 0, None)

    def reference(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """fp32-accumulated (TF32 off), one rounding."""
        with true_fp32_matmul():
            return (x.float() @ weight.float().t()).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        # Both kernels address rows by their stride and assume unit inner stride: a
        # transposed or column-strided operand is read as dense rows, silently.
        assert x.dim() == 2 and x.stride(-1) == 1, "x must be [M, K] with unit inner stride"
        assert weight.dim() == 2 and weight.stride(-1) == 1, (
            "weight must be the stored [N, K] tensor with unit inner stride"
        )
        if x.shape[0] > GEMV_MAX_ROWS:
            # cuBLAS reads x and weight as dense rows whatever their row strides.
            assert x.is_contiguous() and weight.is_contiguous(), (
                "x and weight must be dense row-major above the GEMV's rows"
            )


small_n_bf16_mm = SmallNBf16Mm()
