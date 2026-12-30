# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Hyper-Connections stream entry: `hc` copies of the embedding rows and the entry pre-mix, in one launch."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_BLOCK = 1024  # 16-bit lanes per program: 2 KB of a row read once, written `hc` times


@triton.jit
def _hc_entry_kernel(h_ptr, x_ptr, pre_ptr, D: tl.constexpr, HC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1)
    offs = cb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    v = tl.load(h_ptr + row * D + offs, mask=mask)
    for j in tl.static_range(HC):
        tl.store(x_ptr + (row * HC + j) * D + offs, v, mask=mask)
    if cb == 0:
        k = tl.arange(0, HC)
        tl.store(pre_ptr + row * HC + k, tl.where(k == 0, 1.0, 0.0).to(tl.float32))


class HcEntry(OpWrapper):
    """`h [n, d] -> (x [n, hc, d], pre_mix [n, hc] fp32)`: `hc` copies of each row and `pre_mix[t] = (1, 0, ...)` in
    one launch, the engine's three as pure 16-bit copies (NaN payloads and signed zeros kept: the same bits)."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(why="dep16 MID decode rows 245 (cap 49, k4)", spec=dict(n=245, hc=4, d=5120)),
        Cell(why="dep16 MID decode rows 255 (cap 51, k4)", spec=dict(n=255, hc=4, d=5120)),
        Cell(why="dep16 HI decode rows 1024 (cap 256, k3)", spec=dict(n=1024, hc=4, d=5120)),
        Cell(why="one decode row", spec=dict(n=1, hc=4, d=5120)),
        Cell(
            why="a width that is not a multiple of the program block", spec=dict(n=7, hc=4, d=1000)
        ),
        Cell(why="an attention-DP rank with no rows", spec=dict(n=0, hc=4, d=5120)),
    )
    note = """
    Bit copies (int16 lanes) and the constant entry pre-mix; no arithmetic. Rows past `n` of a larger buffer are never
    read (the grid covers exactly `n` rows). Inputs the kernel does not take (not contiguous, not 16-bit, another
    `hc`, under torch.compile) run the engine's three ops.
    """

    def __call__(self, h: torch.Tensor, hc: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not _kernel_takes(h, hc):
            return _engine_entry(h, hc)
        n, d = h.shape
        x = h.new_empty((n, hc, d))
        pre_mix = torch.empty((n, hc), dtype=torch.float32, device=h.device)
        if n == 0:
            return x, pre_mix
        _hc_entry_kernel[(n, triton.cdiv(d, _BLOCK))](
            h.view(torch.int16), x.view(torch.int16), pre_mix, D=d, HC=hc, BLOCK=_BLOCK, num_warps=4
        )
        return x, pre_mix

    def reference(self, h: torch.Tensor, hc: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The engine's three ops."""
        return _engine_entry(h, hc)

    def is_valid(self, h: torch.Tensor, hc: int) -> None:
        # (inputs the kernel does not take run the engine's ops: `_kernel_takes`)
        assert h.dim() == 2 and hc >= 1, "h [n, d]"


def _kernel_takes(h: torch.Tensor, hc: int) -> bool:
    """Whether the kernel takes `h`: a contiguous 16-bit `[n, d]` CUDA tensor (moved as int16 lanes), `hc` 1, 2, 4 or 8
    (`tl.arange`), outside torch.compile."""
    return (
        h.is_cuda
        and h.dim() == 2
        and h.element_size() == 2
        and h.is_contiguous()
        and hc in (1, 2, 4, 8)
        and not torch.compiler.is_compiling()
    )


def _engine_entry(h: torch.Tensor, hc: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The engine's `h.unsqueeze(1).repeat(1, hc, 1)` and `new_zeros(n, hc, fp32)` with `[:, 0] = 1`."""
    x = h.unsqueeze(1).repeat(1, hc, 1)
    pre_mix = x.new_zeros(h.shape[0], hc, dtype=torch.float32)
    pre_mix[:, 0] = 1.0
    return x, pre_mix


hc_entry = HcEntry()
