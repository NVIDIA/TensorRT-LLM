# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RMS normalization over the last dim via the flashinfer rmsnorm kernel.

Everything a target author needs in order to decide whether this op covers
their case is below, and all of it is checked: `reference` is what CI
compares the kernel against, and `CELLS` is what CI drives. Read the cell
list for the certified range.
"""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

#: (row width, dtype, device) of the strided inputs whose dense-row kernel ``_build_dense_rows`` built.
_DENSE_ROWS_BUILT: set = set()


def _build_dense_rows(x: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
    """Build flashinfer's dense-row kernel for the row width of a strided ``x``, on a scratch row.

    flashinfer compiles two kernels per row width: one for dense rows (the row stride compiled in) and
    one for strided rows (a runtime row stride). A caller that normalizes column slices of a wider
    tensor passes strided rows, except for a single row, which torch reports as contiguous: its first
    one-row call would compile the dense kernel inside that step. Its first strided call, outside
    CUDA-graph capture, builds that kernel instead.
    """
    key = (x.shape[-1], x.dtype, x.device)
    if key in _DENSE_ROWS_BUILT or torch.cuda.is_current_stream_capturing():
        return
    torch.ops.trtllm.flashinfer_rmsnorm(x.new_zeros(1, x.shape[-1]), weight, eps)
    _DENSE_ROWS_BUILT.add(key)


class FlashinferRmsnorm(OpWrapper):
    """`x / sqrt(mean(x^2, -1) + eps) * weight`, one op call, new tensor out.

    Fusion boundary: normalization and weight scaling only. No residual add
    (`flashinfer_fused_add_rmsnorm`), no gemma `(1 + w)` form
    (`flashinfer_gemma_rmsnorm`), no quantization. `x` is not mutated.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # The widths the shipped targets normalize over are in this entry's test.
    # gpt-oss reaches this op only on its residual stream; deepseek reaches it
    # there and on the two lora ranks its MLA projects through, which is why
    # narrow rows are certified at all -- a 512-wide row is one 128-bit vector
    # per lane and takes a different path through the kernel than a 7168-wide
    # one.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="prefill-shaped: enough rows to cross the kernel's grid tiling",
            spec=dict(shape=(2048, 7168), dtype=torch.bfloat16, eps=1e-6),
        ),
    )

    note = """
    Registered only when flashinfer is importable (`IS_FLASHINFER_AVAILABLE`).

    PDL is controlled by `TRTLLM_ENABLE_PDL` (default on) inside the trtllm
    custom op; it changes scheduling, not results, and is not a cell axis.

    The CuTe DSL kernel compiles on first use per row width and row layout
    (dense or strided). A strided 2-D `x` also builds the dense kernel of its
    width on its first eager call (one scratch row), since a one-row slice of
    the same caller is dense.

    fp16 and fp32 inputs are accepted by the op and were measured to work,
    but no shipped target uses them, so they are not cells. TRT-LLM's own
    `RMSNorm` module routes here for fp16/bf16 only.

    `float8_e4m3fn` is the trap this entry cannot guard: the CuTe DSL path's
    dtype table maps it and returns a plausible fp8 rmsnorm rather than
    raising, so a caller who forgets to dequantize gets a result. `is_valid`
    rejects it below. The CUDA-JIT path
    (`FLASHINFER_USE_CUDA_NORM=1`) does raise, but this entry does not
    certify that path.
    """

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if not torch.compiler.is_compiling() and x.dim() == 2 and not x.is_contiguous():
            _build_dense_rows(x, weight, eps)
        return torch.ops.trtllm.flashinfer_rmsnorm(x, weight, eps)

    def reference(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        """fp32-accumulated; the kernel reduces in fp32 and rounds once at the end."""
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (normed * weight.float()).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
        # Only the case the op takes and answers wrongly. Shape and dtype
        # mismatches it rejects itself, loudly, and duplicating that here
        # would only swap its error for a worse one.
        assert x.dtype is not torch.float8_e4m3fn, (
            "float8_e4m3fn is accepted by the kernel's dtype table and returns "
            "a plausible fp8 rmsnorm; dequantize before normalizing"
        )
        assert x.stride(-1) == 1, (
            f"the normalized dim must be contiguous; got stride {x.stride(-1)}"
        )


flashinfer_rmsnorm = FlashinferRmsnorm()
