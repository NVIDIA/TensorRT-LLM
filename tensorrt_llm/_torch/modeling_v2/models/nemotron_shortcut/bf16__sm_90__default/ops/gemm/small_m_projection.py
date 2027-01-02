# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense BF16 projections with small-M kernels on Hopper (SM90)."""

from __future__ import annotations

import functools
from collections.abc import Callable
from types import ModuleType

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

__all__ = ["bf16_small_m_projection", "prepare_small_m_projection"]

# Row-count bounds of the dense small-M kernels: GEMV for 1..2 rows, tensor-core
# K-split for 3..16 rows, cuBLAS otherwise.
_GEMV_MAX_M = 2
_TC_MIN_M = 3
_TC_MAX_M = 16
# Output widths of the K-split kernel with 16 columns per CTA.
_TC_MIN_N = 1280
_TC_MAX_N = 8192
# Output widths of the K-split kernel with 8 columns per CTA for every K from 256. In this
# range its grid stays below one wave of 132 CTAs.
_TC_BN8_MIN_N = 896
_TC_BN8_MAX_N = 1024
# Long rows, K in [_LONG_K_MIN, _LONG_K_MAX), use 16 warps on more CTAs than shorter rows.
# The basis is H100 NVL cold-L2 timings with PDL at K = 5632 for 3, 5, 8 and 16 rows.
# Widths of the 16-column range up to _LONG_K_BN8_MAX_N that are a multiple of 8
# use the 8-column kernel. Other widths keep the 16-column kernel, with 16 warps while its
# grid is below two waves of 132 CTAs. At K = 11264, 16 warps are slower than 8, so the
# range ends below K = 8192.
_LONG_K_MIN = 4096
_LONG_K_MAX = 8192
_LONG_K_BN8_MAX_N = 2816


def _small_m_variant(m: int, n: int, k: int) -> tuple[str, int, int] | None:
    """The dense small-M kernel for an `[m, k] x [n, k].T` product, or None for cuBLAS.

    Returns `(kind, size, warps)` in the form `kernels.gemm.small_m_gemm` compiles.
    """
    if k % 64:
        return None
    if 1 <= m <= _GEMV_MAX_M:
        # A full warp per column needs a multiple of 256 elements per row.
        return ("gemv", m, 32 if k % 256 == 0 and k >= 1024 else 8)
    if not _TC_MIN_M <= m <= _TC_MAX_M:
        return None
    if _TC_BN8_MIN_N <= n <= _TC_BN8_MAX_N and n % 8 == 0 and k >= 256:
        return ("tc_bn8", 0, 16 if k >= 1024 else 8)
    if _TC_MIN_N <= n <= _TC_MAX_N and n % 4 == 0 and k >= 192:
        long_k = _LONG_K_MIN <= k < _LONG_K_MAX
        if long_k and n % 8 == 0 and n <= _LONG_K_BN8_MAX_N:
            return ("tc_bn8", 0, 16)
        tiles = (n + 15) // 16
        many_warps = k >= 1024 and (tiles < 132 or (long_k and tiles < 2 * 132))
        # These K widths split evenly over 3, 5 and 7 warps of 64 elements.
        warps = {192: 3, 320: 5, 896: 7}.get(k, 16 if many_warps else 8)
        return ("tc", (m + 7) // 8, warps)
    return None


@functools.cache
def _small_m_kernels() -> ModuleType:
    """Import the CuTe DSL kernels once, on first use."""
    from ...kernels.gemm import small_m_gemm

    return small_m_gemm


@functools.cache
def _compiled_small_m_kernel(
    kind: str, size: int, warps: int, use_pdl: bool
) -> Callable[..., None]:
    return _small_m_kernels().compile_small_m_kernel(kind, size, warps, use_pdl)


def _small_m_kernel(variant: tuple[str, int, int], use_pdl: bool) -> Callable[..., None]:
    """The compiled kernel of `variant`. Only the K-split kernels launch with PDL."""
    kind, size, warps = variant
    return _compiled_small_m_kernel(kind, size, warps, use_pdl and kind != "gemv")


def prepare_small_m_projection(n: int, k: int, *, use_pdl: bool) -> None:
    """Compile, on the current device, every small-M kernel that an `[n, k]` weight can select.

    Call this at load, before CUDA graph capture, so that no step compiles a kernel.
    `use_pdl` is the PDL setting that the target bound at load and passes to the op.
    """
    variants = {_small_m_variant(m, n, k) for m in range(1, _TC_MAX_M + 1)}
    for variant in sorted(v for v in variants if v is not None):
        _small_m_kernel(variant, use_pdl)


class Bf16SmallMProjection(OpWrapper):
    """`x @ weight.T` for a row-major BF16 weight, with small-M kernels on Hopper.

    The op picks the kernel by the row count of `x` and the weight shape. It picks a GEMV for
    1..2 rows, a tensor-core K-split for 3..16 rows, and cuBLAS for every other shape
    and for an FP32 output. Every kernel accumulates in FP32 and rounds once.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        Cell(
            why="one row with a full warp per column (K a multiple of 256, at least 1024)",
            spec=dict(m=1, n=520, k=1024),
        ),
        Cell(
            why="two rows with eight lanes per column (K = 320) and a partial last CTA",
            spec=dict(m=2, n=200, k=320),
        ),
        Cell(
            why="three rows, one row tile, seven warps (K = 896) and a partial last CTA",
            spec=dict(m=3, n=1288, k=896),
        ),
        Cell(
            why="sixteen rows, two row tiles and sixteen warps (fewer than 132 CTAs)",
            spec=dict(m=16, n=1536, k=1024),
        ),
        Cell(
            why="nine rows with eight warps once the grid reaches 132 CTAs (K below 4096)",
            spec=dict(m=9, n=4096, k=2048),
        ),
        Cell(
            why="eight-column K-split with sixteen warps (K = 5632), activations at a 2-byte offset",
            spec=dict(m=5, n=896, k=5632, offset=1),
        ),
        Cell(
            why="eight-column K-split for long rows up to N = 2816 (K = 4096), 16 rows on 352 CTAs",
            spec=dict(m=16, n=2816, k=4096),
        ),
        Cell(
            why="eight-column K-split with eight warps for K below 1024",
            spec=dict(m=16, n=1024, k=256),
        ),
        Cell(
            why="activation rows whose stride breaks 16-byte alignment, copied first",
            spec=dict(m=4, n=1536, k=1024, row_pad=4),
        ),
        Cell(
            why="seventeen rows 1032 elements apart, above the K-split bound: cuBLAS gets dense rows",
            spec=dict(m=17, n=1536, k=1024, row_pad=8),
        ),
        Cell(
            why="an FP32 output (the TP8 router), which cuBLAS serves",
            spec=dict(m=1, n=512, k=5632, out_dtype=torch.float32),
        ),
        Cell(
            why="K not a multiple of 64, which cuBLAS serves",
            spec=dict(m=2, n=256, k=200),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        use_pdl: bool,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Project the rows of `x`.

        Args:
            x: `[m, k]` BF16 activations.
            weight: `[n, k]` contiguous BF16 weight with a 16-byte aligned base address.
            use_pdl: Launch the K-split kernels with PDL. The target binds this at load.
            out_dtype: Output dtype; None keeps BF16.
        """
        m, k = x.shape
        n = weight.shape[0]
        if m == 0:
            return x.new_empty((0, n), dtype=out_dtype or x.dtype)
        variant = _small_m_variant(m, n, k) if out_dtype is None else None
        if variant is None:
            # cublas_mm checks only the inner stride and reads rows K elements apart.
            if not x.is_contiguous():
                x = x.contiguous()
            return cublas_mm(x, weight.t(), out_dtype=out_dtype)
        kind = variant[0]
        # The kernels read 16-byte runs of each row; the 8-column K-split also needs
        # rows of exactly K elements. A fresh copy satisfies both.
        if (
            x.stride(1) != 1
            or x.stride(0) % 8
            or x.data_ptr() % 16
            or (kind == "tc_bn8" and x.stride(0) != k)
        ):
            x = x.clone(memory_format=torch.contiguous_format)
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        _small_m_kernels().launch_small_m_kernel(
            _small_m_kernel(variant, use_pdl), kind, variant[2], x, weight, out
        )
        return out

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        use_pdl: bool,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """FP32 product rounded once to the output dtype; `use_pdl` does not change it."""
        return (x.float() @ weight.float().t()).to(out_dtype or x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        use_pdl: bool,
        out_dtype: torch.dtype | None = None,
    ) -> None:
        # The kernels read each weight row as one aligned contiguous run of BF16 values.
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise ValueError("x and weight must be BF16")
        if not weight.is_contiguous() or weight.data_ptr() % 16:
            raise ValueError("weight must be contiguous with a 16-byte aligned base address")
        if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
            raise ValueError(f"x {tuple(x.shape)} and weight {tuple(weight.shape)} disagree")


bf16_small_m_projection = Bf16SmallMProjection()
