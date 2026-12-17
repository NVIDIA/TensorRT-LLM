# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A strided row copy as a kernel instead of a copy-engine memcpy node in a decode step graph (byte-exact).

A kernel node keeps the next kernel's programmatic edge (it releases its dependents at once; they still wait for it
to complete before they read), where a memcpy node between two kernels costs a full launch edge on each side. Copies
go through an integer view of the same element size.

Each specialization compiles on its first call, which must run outside CUDA-graph capture (the ModelCore's warm-up).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

_INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
COPY_BLOCK = 1024


@triton.jit
def _rows_copy_kernel(
    dst,
    dst_stride,
    src,
    src_stride,
    ncols,
    USE_PDL: tl.constexpr,
    BLOCK: tl.constexpr,
    EARLY_RELEASE: tl.constexpr = False,
):
    """dst[r, c] = src[r, c] for the program's row r and BLOCK columns (integer elements: a byte copy)."""
    if EARLY_RELEASE:
        tl.extra.cuda.gdc_launch_dependents()
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    if not EARLY_RELEASE:
        tl.extra.cuda.gdc_launch_dependents()
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < ncols
    tl.store(dst + r * dst_stride + c, tl.load(src + r * src_stride + c, mask=m), mask=m)


def _int_view(t: torch.Tensor) -> Optional[torch.Tensor]:
    dt = _INT_VIEW.get(t.element_size())
    return None if dt is None else t.view(dt)


def rows_copy(dst: torch.Tensor, src: torch.Tensor, pdl: bool, early_release: bool = False) -> bool:
    """`dst.copy_(src)` for same-dtype 2-D CUDA tensors with unit column stride (dst's rows may be strided, as a
    column slice of a wider buffer), as one kernel. Returns False, having written nothing, for anything else.

    `pdl` makes the launch's incoming edge programmatic (the kernel waits on its predecessor first). `early_release`
    (only with `pdl`) releases the dependents before the kernel's own grid wait, so a dependent that stages before its
    own wait launches while the copy's predecessor still runs; the dependent's wait still covers the copy, and
    through it the predecessor."""
    if (
        not dst.is_cuda
        or dst.device != src.device
        or dst.dtype != src.dtype
        or dst.dim() != 2
        or src.dim() != 2
        or dst.shape != src.shape
        or dst.numel() == 0
        or (dst.shape[1] > 1 and (dst.stride(1) != 1 or src.stride(1) != 1))
        # Each row is written by its own program: rows of dst must not overlap.
        or (dst.shape[0] > 1 and dst.stride(0) < dst.shape[1])
        or dst.element_size() not in _INT_VIEW
    ):
        return False
    rows, cols = dst.shape
    d, s = _int_view(dst), _int_view(src)
    kw = {"launch_pdl": True} if pdl else {}
    if pdl and early_release:
        kw["EARLY_RELEASE"] = True
    _rows_copy_kernel[(rows, triton.cdiv(cols, COPY_BLOCK))](
        d, dst.stride(0), s, src.stride(0), cols, USE_PDL=pdl, BLOCK=COPY_BLOCK, num_warps=4, **kw
    )
    return True


def pdl_clone(t: torch.Tensor) -> Optional[torch.Tensor]:
    """`t.clone()` of a contiguous CUDA tensor as one PDL-launched copy kernel, or None (the caller clones)."""
    if not isinstance(t, torch.Tensor) or not t.is_cuda or not t.is_contiguous() or t.numel() == 0:
        return None
    out = torch.empty_like(t, memory_format=torch.contiguous_format)
    if not rows_copy(out.view(1, -1), t.view(1, -1), pdl=True):
        return None
    return out
