# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense Marlin NVFP4 projections of the NVFP4 SM90 ModelCore, with a path for many tokens.

`Nvfp4Sm90LargeMDense` projects BF16 rows with one dense NVFP4 weight in the Marlin layout of
``nvfp4_marlin.repack_marlin_linear``:

* a step with fewer than ``min_rows`` tokens runs the Marlin W4A16 GEMM of ``nvfp4_marlin.py``;
* any other step decodes the weight to BF16 with the Triton kernel of
  ``kernels/nvfp4_sm90_large_m/marlin_dequant.py``, in chunks of weight rows that fit the
  caller's workspace, and multiplies each chunk with cuBLAS into its output columns.

The op reads the Marlin weight that the ModelCore already holds; it keeps no second copy. The
ModelCore fixes ``min_rows`` for each weight and allocates the workspace once, at load.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.nvfp4_sm90_large_m.marlin_dequant import dequant_marlin_rows
from ..spans import plain_bits, spans_apart
from .nvfp4_marlin import _dequant_marlin_nvfp4_2d, nvfp4_marlin_mm

__all__ = [
    "Nvfp4Sm90LargeMDense",
    "large_m_chunk_rows",
    "large_m_workspace_elements",
    "nvfp4_sm90_large_m_mm",
    "warm_up_large_m",
]

#: A chunk that does not hold every weight row holds a multiple of 128 rows, the N tile of the
#: Marlin layout, so each chunk's output columns start 256-byte aligned.
_CHUNK_ALIGN = 128
#: The kernel computes its word, scale and output offsets in int32.
_INT32_MAX = (1 << 31) - 1


def large_m_chunk_rows(size_n: int, size_k: int, workspace_elements: int) -> int:
    """Weight rows per chunk for ``[size_n, size_k]`` with a workspace of that many BF16 elements.

    Every weight row when they all fit, else the most multiples of 128 rows that fit, or 0
    when not even 128 rows fit.
    """
    rows = workspace_elements // size_k
    return size_n if rows >= size_n else rows // _CHUNK_ALIGN * _CHUNK_ALIGN


def large_m_workspace_elements(shapes: Iterable[tuple[int, int]], max_bytes: int) -> int:
    """BF16 elements of one workspace for the dense weights ``shapes`` (N, K), at most ``max_bytes``.

    Each weight takes as many rows per chunk as ``max_bytes`` holds (`large_m_chunk_rows`), and
    the workspace holds the largest such chunk; 0 without shapes.
    """
    cap = max_bytes // 2
    return max((large_m_chunk_rows(n, k, cap) * k for n, k in shapes), default=0)


def _chunks(size_n: int, size_k: int, workspace: torch.Tensor) -> list[tuple[int, int]]:
    """``(row0, rows)`` of each chunk, in order."""
    step = large_m_chunk_rows(size_n, size_k, workspace.numel())
    return [(row0, min(step, size_n - row0)) for row0 in range(0, size_n, step)]


def warm_up_large_m(
    weight: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    size_n: int,
    size_k: int,
    workspace: torch.Tensor,
) -> None:
    """Decode every chunk of one weight into ``workspace``, as a step does.

    Call this at load, before CUDA graph capture, for each weight that the op takes: it compiles
    the kernel variants of that weight's chunks, so no step compiles one.
    """
    for row0, rows in _chunks(size_n, size_k, workspace):
        out = workspace[: rows * size_k].view(rows, size_k)
        dequant_marlin_rows(weight, scale, global_scale, out, row0, rows, size_k)


class Nvfp4Sm90LargeMDense(OpWrapper):
    """``bf16(x @ dequant(W).T)`` for BF16 ``x`` ``[M, size_k]`` and a dense Marlin NVFP4 weight."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="Marlin at M=1023, one row below the boundary of 1024",
            spec=dict(rows=1023, n=256, k=256, min_rows=1024, workspace_rows=256),
        ),
        Cell(
            why="dequant + cuBLAS at M=1024, the boundary: one chunk holds every weight row",
            spec=dict(rows=1024, n=256, k=256, min_rows=1024, workspace_rows=256),
        ),
        Cell(
            why="three chunks of 128, 128 and 64 rows: each chunk writes its own output columns",
            spec=dict(rows=24, n=320, k=128, min_rows=16, workspace_rows=128),
        ),
        Cell(
            why="N=200 pads to 256 and K=80 to 128: a 72-row tail chunk, and only the unpadded "
            "columns and rows are decoded",
            spec=dict(rows=40, n=200, k=80, min_rows=40, workspace_rows=128),
        ),
        Cell(
            why="TP4 GDP in-projection at M=512, its boundary: 64 MiB hold 5888 of 7720 rows, so "
            "a 1832-row tail chunk",
            spec=dict(rows=512, n=7720, k=5632, min_rows=512, workspace_bytes=64 << 20),
        ),
        Cell(
            why="attention-DP MLP down projection at M=1024: K=22528, four chunks of 1408 rows",
            spec=dict(rows=1024, n=5632, k=22528, min_rows=1024, workspace_bytes=64 << 20),
        ),
    )

    note = """
    Preconditions: `x` BF16 `[M, size_k]`, size_k a multiple of 16. `weight`, `scale`,
    `global_scale`, `size_n_pad` and `size_k_pad` as for `nvfp4_marlin.Nvfp4MarlinGemm`.
    `min_rows` at least 1, fixed at load. `workspace` a contiguous 16-byte aligned BF16 tensor
    on the device of `x`, allocated at load, that holds at least min(size_n, 128) weight rows
    and shares no byte with `x`, `weight`, `scale` or `global_scale`; each call overwrites it,
    so calls that share it run one after another on one stream.
    `warm_up_large_m` of the weight done at load.

    Selection by shape: a step with fewer than `min_rows` tokens runs Marlin W4A16; any other
    step runs the dequant kernel and cuBLAS for each chunk of weight rows.

    Numerics, dequant path: each decoded weight is rounded once to BF16 (blocks with a
    subnormal E4M3 scale decode to zero, as in Marlin); cuBLAS multiplies the BF16 operands
    with FP32 accumulation and rounds each sum to BF16, where torch's default
    allow_bf16_reduced_precision_reduction lets a split-K GEMM also round its partial sums to
    BF16. Marlin instead rounds the FP32
    sum to BF16 and then multiplies it by the BF16 global scale. So the two paths give other
    bits for the same token, and a token can get different bits below and at `min_rows`.
    `reference` follows the branch that `min_rows` selects.

    Hard limits
      output    row-contiguous BF16 `[M, size_n]`; each chunk is written into its columns
      workspace the only buffer of the dequant path besides the output; for a contiguous `x`
      the op allocates no other memory, so a CUDA graph that captures a call captures no
      allocation but its output (a non-contiguous `x` is copied once)
      offsets   the kernel computes word, scale and workspace offsets in int32
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        global_scale: torch.Tensor,
        size_n: int,
        size_k: int,
        size_n_pad: int,
        size_k_pad: int,
        min_rows: int,
        workspace: torch.Tensor,
    ) -> torch.Tensor:
        rows = x.shape[0]
        if rows < min_rows:
            return nvfp4_marlin_mm(
                x, weight, scale, global_scale, size_n, size_k, size_n_pad, size_k_pad
            )
        xc = x.contiguous()
        out = torch.empty((rows, size_n), dtype=x.dtype, device=x.device)
        for row0, chunk in _chunks(size_n, size_k, workspace):
            w = workspace[: chunk * size_k].view(chunk, size_k)
            dequant_marlin_rows(weight, scale, global_scale, w, row0, chunk, size_k)
            # A column slice of the row-major output is a valid cuBLAS output: no copy.
            torch.mm(xc, w.t(), out=out if chunk == size_n else out[:, row0 : row0 + chunk])
        return out

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        global_scale: torch.Tensor,
        size_n: int,
        size_k: int,
        size_n_pad: int,
        size_k_pad: int,
        min_rows: int,
        workspace: torch.Tensor,
    ) -> torch.Tensor:
        """The dequant branch rounds the exact decode of the Marlin operands to BF16, multiplies
        in true FP32 and rounds once; the other branch takes the Marlin reference."""
        if x.shape[0] < min_rows:
            return nvfp4_marlin_mm.reference(
                x, weight, scale, global_scale, size_n, size_k, size_n_pad, size_k_pad
            )
        w = _dequant_marlin_nvfp4_2d(weight, scale, global_scale, size_n_pad, size_k_pad)
        w = w[:size_n, :size_k].to(torch.bfloat16).float()
        with true_fp32_matmul():
            return (x.float() @ w.T).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        global_scale: torch.Tensor,
        size_n: int,
        size_k: int,
        size_n_pad: int,
        size_k_pad: int,
        min_rows: int,
        workspace: torch.Tensor,
    ) -> None:
        nvfp4_marlin_mm.is_valid(
            x, weight, scale, global_scale, size_n, size_k, size_n_pad, size_k_pad
        )
        assert min_rows >= 1
        # The kernel writes the workspace through a raw pointer at the row stride size_k.
        assert workspace.dtype == torch.bfloat16 and workspace.ndim == 1
        assert workspace.is_contiguous() and workspace.data_ptr() % 16 == 0
        assert workspace.device == x.device
        # The kernel writes the decoded weights through the pointer, and `torch.mm` reads them
        # through the workspace view: a negated view gives the product of negated weights.
        assert plain_bits(workspace), (
            "the kernel writes the stored bits: no negated or conjugated view"
        )
        # The kernel writes decoded weights into the workspace while it reads the Marlin
        # operands, and before cuBLAS reads `x`: a shared byte gives a wrong product.
        for operand in (x, weight, scale, global_scale):
            assert spans_apart(workspace, operand)
        assert large_m_chunk_rows(size_n, size_k, workspace.numel()) > 0
        assert weight.numel() <= _INT32_MAX and scale.numel() <= _INT32_MAX
        assert workspace.numel() <= _INT32_MAX


nvfp4_sm90_large_m_mm = Nvfp4Sm90LargeMDense()
