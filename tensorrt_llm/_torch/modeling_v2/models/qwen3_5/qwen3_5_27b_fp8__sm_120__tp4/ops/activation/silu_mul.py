# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SwiGLU activation of the MLP: ``silu(gate) * up`` over a fused ``[T, 2 * I]`` gate_up projection (Triton, fp32).

Call signature::

    silu_mul(gate_up) -> out        # [T, 2 * I] = [gate | up] halves -> [T, I]

Per-rank TP4 intermediate I = 4352. New contiguous bf16 output; one rounding.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


@triton.jit
def _kernel(X, Y, stride_x, stride_y, inter, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < inter
    gate = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(X + row * stride_x + inter + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        Y + row * stride_y + cols, (gate * tl.sigmoid(gate) * up).to(Y.dtype.element_ty), mask=mask
    )


class SiluMul(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(why="decode 1 token", spec=dict(tokens=1, inter=4352)),
        Cell(why="decode 64 tokens", spec=dict(tokens=64, inter=4352)),
        Cell(why="prefill 2048 tokens", spec=dict(tokens=2048, inter=4352)),
    )

    note = """
    Metadata consumed: none. Preconditions: 2-D contiguous-rows input with even width. Numerics: fp32, one bf16
    rounding; within the default bf16 band of the fp32 reference.
    """

    def __call__(self, gate_up: torch.Tensor) -> torch.Tensor:
        T, two_i = gate_up.shape
        inter = two_i // 2
        out = torch.empty(T, inter, dtype=gate_up.dtype, device=gate_up.device)
        if T:
            _kernel[(T, triton.cdiv(inter, 1024))](
                gate_up, out, gate_up.stride(0), out.stride(0), inter, BLOCK=1024
            )
        return out

    def reference(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.float().chunk(2, dim=-1)
        return (torch.nn.functional.silu(gate) * up).to(gate_up.dtype)

    def is_valid(self, gate_up: torch.Tensor) -> None:
        assert gate_up.dim() == 2 and gate_up.shape[1] % 2 == 0 and gate_up.stride(-1) == 1


silu_mul = SiluMul()
