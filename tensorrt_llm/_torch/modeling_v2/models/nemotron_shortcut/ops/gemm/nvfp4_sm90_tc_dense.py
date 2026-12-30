# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense NVFP4 projections of the NVFP4 SM90 ModelCore, with a kernel for few tokens.

`Nvfp4TcDenseSm90` projects BF16 rows with one dense NVFP4 weight:

* a step with at most ``max_rows`` tokens runs the CuTe DSL kernel of
  ``kernels/nvfp4_sm90_small_m/nvfp4_tc_dense.py`` on the linear NVFP4 layout;
* any other step runs the Marlin W4A16 GEMM of ``nvfp4_marlin.py`` when the call gives the
  Marlin layout of the same weight, or else the linear W4A16 GEMM of ``nvfp4_w4a16.py``. A call
  that also gives a large-M workspace runs the Marlin layout through ``nvfp4_sm90_large_m.py``,
  which decodes it to BF16 for cuBLAS from ``large_m_rows`` tokens up.

The kernel reads only the linear layout. A ModelCore that keeps a weight in the Marlin
layout keeps a linear copy beside it for this op. The ModelCore fixes ``max_rows`` for each
weight at load.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable
from types import ModuleType

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..spans import one_device, plain_bits, spans_apart
from .nvfp4_marlin import nvfp4_marlin_mm
from .nvfp4_sm90_large_m import nvfp4_sm90_large_m_mm
from .nvfp4_w4a16 import _dequant_linear_reference, nvfp4_w4a16_mm

__all__ = [
    "Nvfp4TcDenseSm90",
    "nvfp4_tc_dense_mm",
    "precompile_tc_dense",
    "tc_dense_configs",
    "tc_dense_supports",
]

#: K of one step of a kernel warp.
_K_TILE = 128
#: The most tokens of the kernel: eight tiles of the 8 tokens of one m16n8k16 MMA.
_MAX_ROWS = 64


def tc_dense_supports(n: int, k: int) -> bool:
    """Return whether the kernel takes a dense weight ``[n, k]``: K must be a multiple of 128."""
    return n > 0 and k > 0 and k % _K_TILE == 0


def _pick_divisor(chunks: int, candidates: tuple[int, ...]) -> int:
    """Return the first candidate that divides ``chunks``, or 0."""
    for cand in candidates:
        if cand <= chunks and chunks % cand == 0:
            return cand
    return 0


def _config(rows: int, n: int, k: int) -> tuple[int, int, int, int, bool]:
    """Return ``(m_tiles, n_warps, nt_per_warp, k_warps, use_prefetch)`` for ``rows`` tokens.

    The tiles follow single-GPU timings of the kernel on 132-SM Hopper parts for the dense
    shapes of one model: 16, 32 or 64 weight rows per CTA by N, K warps that divide the K
    steps of 128.
    """
    m_tiles = min(8, (rows + 7) // 8)
    chunks = k // _K_TILE
    if m_tiles == 1:
        if n == 7720 and chunks == 44:
            return (1, 1, 2, 11, True)
        if n > 2048 and chunks == 14:
            return (1, 1, 1, 7, True)
        if n > 2048 and chunks == 8:
            return (1, 1, 1, 8, False)
        if n > 2048 and chunks == 7:
            return (1, 1, 1, 7, False)
        if n > 2048 and chunks == 5:
            return (1, 1, 1, 5, False)
    if n > 6144:
        # 64 rows per CTA.
        n_warps, nt_per_warp = 2, 2
        if chunks >= 8 and chunks % 4 == 0:
            k_warps = 4
        else:
            k_warps = _pick_divisor(chunks, (7, 6, 5, 4, 2, 1)) or min(chunks, 4)
    elif n > 2048:
        # 32 rows per CTA.
        if m_tiles >= 8:
            n_warps, nt_per_warp = 2, 1
            if chunks >= 20 and chunks % 4 == 0:
                k_warps = 4
            else:
                k_warps = _pick_divisor(chunks, (7, 6, 5, 4, 2, 1)) or min(chunks, 4)
        elif n > 4224 and m_tiles >= 4 and chunks >= 32 and chunks % 4 == 0:
            n_warps, nt_per_warp, k_warps = 2, 1, 4
        else:
            n_warps, nt_per_warp = 1, 2
            k_warps = _pick_divisor(chunks, (11, 7, 6, 5, 8, 4, 2, 1)) or (
                8 if chunks >= 8 else min(chunks, 4)
            )
    else:
        # 16 rows per CTA, so that a narrow N still fills the SMs.
        n_warps, nt_per_warp = 1, 1
        k_warps = _pick_divisor(chunks, (11, 8, 7, 6, 5, 4, 2, 1)) or (
            8 if chunks >= 8 else min(chunks, 4)
        )
    return (m_tiles, n_warps, nt_per_warp, k_warps, chunks > k_warps)


def tc_dense_configs(n: int, k: int, max_rows: int) -> frozenset[tuple[int, int, int, int, bool]]:
    """Return the kernel variants that steps of 1 to ``max_rows`` tokens run for ``[n, k]``."""
    return frozenset(_config(rows, n, k) for rows in range(1, max_rows + 1))


@functools.cache
def _kernels() -> ModuleType:
    """Import the kernel module at its first use; it imports CuTe DSL."""
    from ...kernels.nvfp4_sm90_small_m import nvfp4_tc_dense

    return nvfp4_tc_dense


def precompile_tc_dense(
    device: torch.device, configs: Iterable[tuple[int, int, int, int, bool]]
) -> None:
    """Compile the kernel variants ``configs`` on ``device``.

    Call this at load, before CUDA graph capture. A kernel call of a variant that is not
    compiled raises RuntimeError.
    """
    _kernels().precompile(device, configs)


class Nvfp4TcDenseSm90(OpWrapper):
    """``bf16(x @ dequant(W).T)`` for BF16 ``x`` ``[M, K]`` and a dense NVFP4 weight ``[N, K]``."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="kernel at M=5 for the TP4 GDP in-projection: N=7720 leaves a half 16-row tile, "
            "32 rows per CTA, 11 K warps with prefetch",
            spec=dict(rows=5, n=7720, k=5632, max_rows=32, marlin=True),
        ),
        Cell(
            why="kernel at M=32, the limit of the GDP in-projection: four token tiles, "
            "64 rows per CTA",
            spec=dict(rows=32, n=7720, k=5632, max_rows=32, marlin=True),
        ),
        Cell(
            why="Marlin at M=33, above the limit of the GDP in-projection",
            spec=dict(rows=33, n=7720, k=5632, max_rows=32, marlin=True),
        ),
        Cell(
            why="kernel at M=40, the limit of the TP4 shared-expert down projection: five "
            "token tiles, one 64-bit store for four rows",
            spec=dict(rows=40, n=5632, k=1792, max_rows=40, marlin=False),
        ),
        Cell(
            why="linear W4A16 at M=41, above that limit, for a weight without a Marlin layout",
            spec=dict(rows=41, n=5632, k=1792, max_rows=40, marlin=False),
        ),
        Cell(
            why="kernel at M=64, its token limit, for the TP4 GDP out-projection: K=640 has "
            "five K steps, so no prefetch",
            spec=dict(rows=64, n=5632, k=640, max_rows=64, marlin=True),
        ),
        Cell(
            why="kernel at M=1 for the TP4 shared-expert up projection: 16 rows per CTA",
            spec=dict(rows=1, n=1792, k=5632, max_rows=64, marlin=True),
        ),
        Cell(
            why="kernel at M=13 with one K step and odd N=37: one K warp stores from "
            "registers, one element at a time",
            spec=dict(rows=13, n=37, k=128, max_rows=64, marlin=False),
        ),
        Cell(
            why="kernel at M=8, the limit of the TP4 MLP shape 5632x5632: 32 rows per CTA",
            spec=dict(rows=8, n=5632, k=5632, max_rows=8, marlin=True),
        ),
        Cell(
            why="max_rows=0 keeps every step on Marlin, as for a part outside the shape table",
            spec=dict(rows=2, n=256, k=256, max_rows=0, marlin=True),
        ),
        Cell(
            why="large-M dequant + cuBLAS at M=1024 for the TP4 MLP shape 5632x5632, above the "
            "kernel limit 8, with a large-M workspace of 64 MiB",
            spec=dict(rows=1024, n=5632, k=5632, max_rows=8, marlin=True, large_m_rows=1024),
        ),
    )

    note = """
    Preconditions: `x` BF16 `[M, K]`. `weight` uint8 `[N, K/2]` E2M1 (element 2i in the low
    nibble of byte i), `weight_scale` uint8 `[N, K/16]` E4M3 bits and `weight_scale_2` FP32
    with one element: the linear layout of `nvfp4_w4a16`, contiguous, the weight 16-byte and
    the scales 2-byte aligned. `max_rows` is 0 or at most 64, with K a multiple of 128 and
    `precompile_tc_dense` of `tc_dense_configs` of the shape done. The Marlin operands are
    all None, or the `repack_marlin_linear` layout of the same weight with its padded sizes.
    `large_m_workspace` is None, or, with the Marlin operands, the workspace and
    `large_m_rows` the boundary of `nvfp4_sm90_large_m.Nvfp4Sm90LargeMDense`. The workspace
    shares no byte with the linear operands.

    Selection by shape: a step with 1 to `max_rows` tokens runs the kernel; any other step
    runs Marlin W4A16 with the Marlin operands, or linear W4A16 without them. With a large-M
    workspace, a step with at least `large_m_rows` tokens runs the large-M dequant path.

    Numerics, kernel: each decoded weight is exact in BF16, subnormal E4M3 block scales
    included; the products with the BF16 activations are exact and the sum is in FP32,
    multiplied once by weight_scale_2 in FP32 and rounded once to BF16. The kernel has no
    atomics: two calls on the same input give the same bits, with or without a CUDA graph.

    Numerics, other steps: those of `nvfp4_marlin.Nvfp4MarlinGemm` (blocks with a subnormal
    E4M3 scale decode to zero; BF16 global scale), of `nvfp4_w4a16.Nvfp4W4A16Projection`
    (weights rounded to BF16) or of `nvfp4_sm90_large_m.Nvfp4Sm90LargeMDense`. So a token can
    get different bits at M <= max_rows and above. `reference` follows the branch that
    `max_rows` and the operands select.

    Hard limits
      x        the kernel reads a contiguous, 16-byte aligned `x`; the op copies one that
               is not
      output   row-contiguous BF16 `[M, N]`
      kernels  a kernel call of a variant that `precompile_tc_dense` did not compile raises
               RuntimeError
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        max_rows: int,
        marlin_weight: torch.Tensor | None,
        marlin_scale: torch.Tensor | None,
        marlin_global_scale: torch.Tensor | None,
        size_n_pad: int,
        size_k_pad: int,
        large_m_rows: int = 0,
        large_m_workspace: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows, k = x.shape
        n = weight.shape[0]
        if 0 < rows <= max_rows:
            xc = x.contiguous()
            if xc.data_ptr() % 16:
                xc = xc.clone()
            config = _config(rows, n, k)
            return _kernels().run(config, xc, weight, weight_scale, weight_scale_2)
        if marlin_weight is None:
            return nvfp4_w4a16_mm(x, weight, weight_scale, weight_scale_2)
        if large_m_workspace is not None:
            return nvfp4_sm90_large_m_mm(
                x,
                marlin_weight,
                marlin_scale,
                marlin_global_scale,
                n,
                k,
                size_n_pad,
                size_k_pad,
                large_m_rows,
                large_m_workspace,
            )
        return nvfp4_marlin_mm(
            x,
            marlin_weight,
            marlin_scale,
            marlin_global_scale,
            n,
            k,
            size_n_pad,
            size_k_pad,
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        max_rows: int,
        marlin_weight: torch.Tensor | None,
        marlin_scale: torch.Tensor | None,
        marlin_global_scale: torch.Tensor | None,
        size_n_pad: int,
        size_k_pad: int,
        large_m_rows: int = 0,
        large_m_workspace: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The kernel branch decodes the linear weight exactly, multiplies in true FP32 and
        rounds once; the other branches take the reference of the op they run.
        """
        rows, k = x.shape
        n = weight.shape[0]
        if 0 < rows <= max_rows:
            w = _dequant_linear_reference(weight, weight_scale, weight_scale_2)
            with true_fp32_matmul():
                return (x.float() @ w.T).to(x.dtype)
        if marlin_weight is None:
            with true_fp32_matmul():
                return nvfp4_w4a16_mm.reference(x, weight, weight_scale, weight_scale_2)
        if large_m_workspace is not None:
            return nvfp4_sm90_large_m_mm.reference(
                x,
                marlin_weight,
                marlin_scale,
                marlin_global_scale,
                n,
                k,
                size_n_pad,
                size_k_pad,
                large_m_rows,
                large_m_workspace,
            )
        return nvfp4_marlin_mm.reference(
            x,
            marlin_weight,
            marlin_scale,
            marlin_global_scale,
            n,
            k,
            size_n_pad,
            size_k_pad,
        )

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        max_rows: int,
        marlin_weight: torch.Tensor | None,
        marlin_scale: torch.Tensor | None,
        marlin_global_scale: torch.Tensor | None,
        size_n_pad: int,
        size_k_pad: int,
        large_m_rows: int = 0,
        large_m_workspace: torch.Tensor | None = None,
    ) -> None:
        # The kernel reads the weight and scales through raw pointers at the sizes of x and
        # weight; it checks neither strides nor dtypes of them.
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        (rows, k), n = x.shape, weight.shape[0]
        assert weight.dtype == torch.uint8 and weight.shape == (n, k // 2)
        assert weight.is_contiguous() and weight.data_ptr() % 16 == 0
        assert weight_scale.dtype == torch.uint8 and weight_scale.shape == (n, k // 16)
        assert weight_scale.is_contiguous() and weight_scale.data_ptr() % 2 == 0
        assert weight_scale_2.dtype == torch.float32 and weight_scale_2.numel() == 1
        # `contiguous` keeps a negated view of `x`, and the kernel reads its stored bits.
        assert plain_bits(x, weight, weight_scale, weight_scale_2), (
            "the kernel reads the stored bits: no negated or conjugated view"
        )
        marlin = (marlin_weight, marlin_scale, marlin_global_scale)
        assert one_device(x, weight, weight_scale, weight_scale_2, *marlin, large_m_workspace), (
            "the kernels read every tensor on one device"
        )
        assert 0 <= max_rows <= _MAX_ROWS
        if max_rows:
            assert tc_dense_supports(n, k)
        assert all(t is None for t in marlin) or all(t is not None for t in marlin)
        if marlin_weight is None and not 0 < rows <= max_rows:
            # This step runs the linear W4A16 GEMM, which also needs K to be a multiple of 16.
            nvfp4_w4a16_mm.is_valid(x, weight, weight_scale, weight_scale_2)
        if marlin_weight is not None:
            nvfp4_marlin_mm.is_valid(
                x,
                marlin_weight,
                marlin_scale,
                marlin_global_scale,
                n,
                k,
                size_n_pad,
                size_k_pad,
            )
        if large_m_workspace is not None:
            # The large-M path reads the Marlin layout; a linear part has no large-M path.
            assert marlin_weight is not None and large_m_rows > max_rows
            nvfp4_sm90_large_m_mm.is_valid(
                x,
                marlin_weight,
                marlin_scale,
                marlin_global_scale,
                n,
                k,
                size_n_pad,
                size_k_pad,
                large_m_rows,
                large_m_workspace,
            )
            # A large-M step writes the workspace, and a later step of the kernel reads the
            # linear operands: a shared byte gives that step a wrong product.
            linear = (weight, weight_scale, weight_scale_2)
            assert all(spans_apart(large_m_workspace, t) for t in linear), (
                "the large-M workspace shares no byte with the linear operands"
            )


nvfp4_tc_dense_mm = Nvfp4TcDenseSm90()
